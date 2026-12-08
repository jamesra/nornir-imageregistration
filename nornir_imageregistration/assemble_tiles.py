"""
Created on Oct 28, 2013

Deals with assembling images composed of mosaics or dividing images into tiles
"""

import atexit
import copy
from collections import deque
import contextlib
import gc
import logging
import multiprocessing
import os
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Deque, Iterable, List, Optional, Tuple
import weakref

import numpy as np
from numpy.typing import DTypeLike, NDArray

import nornir_imageregistration
import nornir_imageregistration.assemble as assemble
import nornir_imageregistration.transformed_image_data
import nornir_imageregistration.transformed_image_data_temp_files
import nornir_pools
import nornir_shared.prettyoutput as prettyoutput
import nornir_shared.tasktimer

from nornir_imageregistration.env_flags import env_flag, is_basic_falsey, is_basic_truthy
from nornir_imageregistration.type_info import ShapeLike
from nornir_imageregistration.image_filter_cache import WindowFilterCache
from nornir_imageregistration.distance import CreateDistanceImage

# from nornir_imageregistration.files.mosaicfile import MosaicFile
# from nornir_imageregistration.mosaic import Mosaic
# import nornir_imageregistration.transforms.meshwithrbffallback as meshwithrbffallback
# import nornir_imageregistration.transforms.triangulation as triangulation


distance_image_cache = WindowFilterCache('distance', CreateDistanceImage)

_DEFAULT_MAX_ASSEMBLE_BUFFER_BYTES = assemble._DEFAULT_MAX_ASSEMBLE_BUFFER_BYTES

# Tile prefetch tuning (network/NAS-optimised defaults for 2 GB/core systems).
# _PREFETCH_WORKERS: threads that read tiles from disk/network concurrently.
#   8 simultaneous reads saturates a typical 10GbE NAS; lower to 4 if the
#   NAS shows contention, raise toward 16 if the GPU still stalls.
# _PREFETCH_DEPTH: tiles kept in-flight ahead of the current GPU position.
#   2× worker count so the queue is never empty even under high latency.
#   Worst-case host RAM cost = _PREFETCH_DEPTH × tile_size
#   (e.g. 16 × 32 MB = 512 MB for 4096×4096 uint16 tiles).
_PREFETCH_WORKERS: int = 8
_PREFETCH_DEPTH: int = 16
# GPU tile warps: overlap per-tile CPU prep (inverse transform, deepcopy) while
# map_coordinates stays serialised via _gpu_warp_lock in assemble.SourceImageToTargetSpace.
_TRANSFORM_WORKERS: int = max(2, min(os.cpu_count() or 4, 8))

_distance_cache_lock = threading.Lock()
_composite_lock = threading.Lock()

# Per-assemble-pass cache of scaled transforms keyed by (tile_id, source_scale, target_scale).
# Cleared at the end of TilesToImage so InverseInterpolator built on first use is reused
# if TransformTile is invoked again for the same tile and scales within one assemble.
_scaled_transform_assemble_cache: dict[tuple[int, float, float], nornir_imageregistration.ITransform] | None = None


# Defined in assemble.py so TransformImage can apply the same ceiling; assemble_tiles
# imports assemble, not the other way round. Re-exported here under the original names
# because callers and tests already reach for them on this module.
_max_assemble_buffer_bytes = assemble._max_assemble_buffer_bytes
_raise_if_assemble_buffer_too_large = assemble._raise_if_assemble_buffer_too_large


def _use_memmap() -> bool:
    """Whether assemble buffers spill to ``np.memmap`` temp files.

    Always False: the memmap path fails when assembling tiles on a cluster
    (see ``IDOCTests.test_AssembleTilesIDoc``). Cleanup for the disabled path
    (``weakref.finalize`` + ``atexit`` sweeper) stays in place so re-enabling
    is not a second cleanup rewrite.
    """
    return False


nextNumpyMemMapFilenameIndex = 0


def GetProcessAndThreadUniqueString():
    """We use the index because if the same thread makes a new tile of the same size and the original has not been garbage collected yet we get errors"""
    global nextNumpyMemMapFilenameIndex
    nextNumpyMemMapFilenameIndex += 1
    return "%d_%d_%d" % (os.getpid(), threading.get_ident(), nextNumpyMemMapFilenameIndex)


def CompositeImage(FullImage, SubImage, offset):
    minX = offset[1]
    minY = offset[0]
    maxX = minX + SubImage.shape[1]
    maxY = minY + SubImage.shape[0]

    iNonZero = SubImage > 0.0

    temp = FullImage[minY:maxY, minX:maxX]

    temp[iNonZero] = SubImage[iNonZero]

    # FullImage[minY:maxY, minX:maxX] += SubImage
    FullImage[minY:maxY, minX:maxX] = temp

    return FullImage


def CompositeImageWithZBuffer(FullImage, FullZBuffer, SubImage, SubZBuffer, offset):
    canvas_h, canvas_w = FullImage.shape[:2]
    minX = int(offset[1])
    minY = int(offset[0])
    maxX = minX + SubImage.shape[1]
    maxY = minY + SubImage.shape[0]

    src_y0 = 0
    src_x0 = 0
    if minY < 0:
        src_y0 = -minY
        minY = 0
    if minX < 0:
        src_x0 = -minX
        minX = 0
    maxY = min(canvas_h, maxY)
    maxX = min(canvas_w, maxX)
    if minY >= maxY or minX >= maxX:
        return

    sub_image = SubImage[src_y0:src_y0 + (maxY - minY), src_x0:src_x0 + (maxX - minX)]
    sub_zbuffer = SubZBuffer[src_y0:src_y0 + (maxY - minY), src_x0:src_x0 + (maxX - minX)]

    if (np.array([maxY - minY, maxX - minX]) != sub_zbuffer.shape).any():
        raise ValueError("Buffers do not have the same dimensions")

    full_slice = FullZBuffer[minY:maxY, minX:maxX]
    # Strict > so uninitialized/sentinel z-buffer (== max) is not replaced by invalid tile margins.
    # Skip zero-valued samples so padding holes do not block overlapping neighbors.
    iUpdate = (full_slice > sub_zbuffer) & (sub_image != 0)
    FullImage[minY:maxY, minX:maxX][iUpdate] = sub_image[iUpdate]
    full_slice[iUpdate] = sub_zbuffer[iUpdate]

    return


def __MaxZBufferValue(dtype):
    return np.finfo(dtype).max


# Backing files for memmap assemble buffers, swept at exit by
# _sweep_memmap_temp_files. Paths only: holding array references here would keep
# the mappings alive and guarantee the deletion failure we are avoiding.
_memmap_temp_files: set[str] = set()
_memmap_temp_files_lock = threading.Lock()


def _register_memmap_temp_file(path: str) -> None:
    """Track a memmap backing file so the exit sweeper can retry deleting it."""
    with _memmap_temp_files_lock:
        _memmap_temp_files.add(path)


def _remove_memmap_backing_file(path: str) -> None:
    """Delete a memmap's backing file, tolerating a mapping that is still open.

    Registered through weakref.finalize, which at interpreter shutdown can run
    before NumPy releases the mapping. Deleting a mapped file is a
    PermissionError on Windows (WinError 32), and raising out of
    weakref._exitfunc reaches no handler. POSIX permits unlinking a mapped file,
    so this only bites on Windows.

    Failure is not the end of the story: the path stays registered and
    _sweep_memmap_temp_files retries after the mappings are gone.

    Logging is guarded because module globals may already be torn down by the
    time a shutdown finalizer runs.
    """
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        try:
            logging.getLogger(__name__).debug(
                "Could not delete memmap backing file %s yet; deferring to the exit sweeper.",
                path)
        except Exception:
            pass
        return

    try:
        with _memmap_temp_files_lock:
            _memmap_temp_files.discard(path)
    except Exception:
        pass


@atexit.register
def _sweep_memmap_temp_files() -> None:
    """Delete memmap backing files that were still mapped when first attempted.

    The gc pass reclaims buffers that went out of scope but had not been
    collected yet, and their files then unlink cleanly on Windows.

    Known limitation: a buffer still referenced by a live global at exit is
    *not* reclaimed, because atexit runs before module globals are cleared. Its
    mapping stays open and Windows refuses to unlink a mapped file, so that file
    survives until the OS temp sweeper takes it. Forcing the issue would mean
    closing a mapping that live code may still hold, trading a leaked temp file
    for a possible access violation -- not worth it for a temp file.
    """
    with _memmap_temp_files_lock:
        paths = sorted(_memmap_temp_files)
        _memmap_temp_files.clear()

    if not paths:
        return

    gc.collect()

    for path in paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            continue
        except OSError:
            try:
                logging.getLogger(__name__).debug(
                    "Leaving memmap backing file %s for the OS temp sweeper.", path)
            except Exception:
                pass


def EmptyDistanceBuffer(shape: ShapeLike, dtype: DTypeLike | None = None):
    dtype = np.float16 if dtype is None else dtype

    xp = nornir_imageregistration.GetComputationModule()

    if _use_memmap():  # use_memmap:
        full_distance_image_array_path = os.path.join(nornir_imageregistration.gettempdir(),
                                                      'distance_image_%dx%d_%s.npy' % (
                                                          shape[0], shape[1], GetProcessAndThreadUniqueString()))
        fullImageZbuffer = np.memmap(full_distance_image_array_path, dtype=dtype, mode='w+', shape=shape)  # type: ignore[call-overload]
        fullImageZbuffer.fill(__MaxZBufferValue(dtype))
        # This branch previously registered no cleanup at all, so every distance
        # buffer leaked its backing file for the lifetime of the temp directory.
        _register_memmap_temp_file(full_distance_image_array_path)
        weakref.finalize(fullImageZbuffer, _remove_memmap_backing_file, full_distance_image_array_path)
        return fullImageZbuffer
        # fullImageZbuffer = np.memmap(full_distance_image_array_path, dtype=np.float16, mode='r+', shape=shape)
    else:
        return xp.full(shape, __MaxZBufferValue(dtype), dtype=dtype)


def __CreateOutputBufferForArea(Height: int, Width: int, dtype: DTypeLike):
    """Create output images using the passed width and height."""
    _raise_if_assemble_buffer_too_large(int(Height), int(Width), dtype)

    fullImage = None
    fullImage_shape = (int(Height), int(Width))

    if _use_memmap():  # use_memmap:
        # Path before try so a failed join/open does not UnboundLocalError in except.
        fullimage_array_path = os.path.join(nornir_imageregistration.gettempdir(), 'image_%dx%d_%s.npy' % (
            fullImage_shape[0], fullImage_shape[1], GetProcessAndThreadUniqueString()))
        try:
            fullImage = np.memmap(fullimage_array_path, dtype=dtype, mode='w+', shape=fullImage_shape)
            fullImage.fill(0)
            _register_memmap_temp_file(fullimage_array_path)
            weakref.finalize(fullImage, _remove_memmap_backing_file, fullimage_array_path)
        except Exception:
            prettyoutput.LogErr("Unable to open memory mapped file %s." % fullimage_array_path)
            raise
        fullImageZbuffer = EmptyDistanceBuffer(fullImage.shape)
    else:
        xp = nornir_imageregistration.GetComputationModule()
        fullImage = xp.zeros(fullImage_shape, dtype=dtype)
        fullImageZbuffer = EmptyDistanceBuffer(fullImage.shape)

    return fullImage, fullImageZbuffer


def _prefetch_tile_image(tile: nornir_imageregistration.tile.Tile) -> None:
    """Access tile.Image so it is loaded and cached before the main thread needs it."""
    _ = tile.Image


def _assemble_prefetch_enabled() -> bool:
    """Return True when TilesToImage should prefetch upcoming tile PNGs on a thread pool."""
    raw = env_flag('NORNIR_ASSEMBLE_PREFETCH')
    if is_basic_falsey(raw):
        return False
    if is_basic_truthy(raw):
        return True
    return (nornir_imageregistration.GetActiveComputationLib()
            == nornir_imageregistration.ComputationLib.cupy)


def _assemble_grid_extrapolate() -> bool:
    """Whether tile warps request RBF/grid extrapolation outside the discrete mesh."""
    raw = env_flag('NORNIR_ASSEMBLE_GRID_EXTRAPOLATE')
    if is_basic_falsey(raw):
        return False
    if is_basic_truthy(raw):
        return True
    # Production default: skip RBF extrapolation for assemble; edge tiles are rare and costly.
    return False


@contextlib.contextmanager
def _scaled_transform_cache_scope():
    """Enable scaled-transform reuse for the duration of one TilesToImage pass."""
    global _scaled_transform_assemble_cache
    prior = _scaled_transform_assemble_cache
    _scaled_transform_assemble_cache = {}
    try:
        yield
    finally:
        _scaled_transform_assemble_cache = prior


def _scale_key(source_space_scale: float, target_space_scale: float) -> tuple[float, float]:
    return (float(source_space_scale), float(target_space_scale))


def _build_scaled_transform(
        base_transform: nornir_imageregistration.ITransform,
        source_space_scale: float,
        target_space_scale: float) -> nornir_imageregistration.ITransform:
    """Return a transform scaled for the requested source/target pyramid levels."""
    transform = base_transform
    if source_space_scale == target_space_scale:
        if source_space_scale != 1.0:
            scaled_transform = __CreateScalableTransformCopy(base_transform)
            scaled_transform.Scale(source_space_scale)
            transform = scaled_transform
    else:
        if not isinstance(base_transform, nornir_imageregistration.transforms.ITransformRelativeScaling):
            return _rigid_as_scaled_similarity(base_transform, source_space_scale, target_space_scale)
        # One copy takes both scales; copying base_transform again for ScaleFixed dropped ScaleWarped.
        scaled_transform = __CreateScalableTransformCopy(base_transform)
        if source_space_scale != 1.0:
            scaled_transform.ScaleWarped(source_space_scale)  # type: ignore[attr-defined]

        if target_space_scale != 1.0:
            scaled_transform.ScaleFixed(target_space_scale)  # type: ignore[attr-defined]
        transform = scaled_transform
    return transform


def _rigid_as_scaled_similarity(
        transform: nornir_imageregistration.ITransform,
        source_space_scale: float,
        target_space_scale: float) -> nornir_imageregistration.ITransform:
    """A rigid transform as a similarity for tile images at source_space_scale drawn at target_space_scale.

    Translated_*.mosaic tiles are rigid and have no separate source and target scale, so a ds64 image from ds16
    tiles failed on ScaleWarped. With R the rotation and o = T(0): T(p) = R p + o, and the scaled map is
    p_img -> target * T(p_img / source) = (target / source) R p_img + target * o, a CenteredSimilarity2DTransform
    centred on the source origin.
    """
    transforms = nornir_imageregistration.transforms
    if not isinstance(transform, transforms.RigidTranslation) or transform.flip_ud:
        raise ValueError(f"{type(transform).__name__} cannot take different source and target scales")
    origin = np.asarray(transform.Transform(np.zeros((1, 2), dtype=np.float64)), dtype=np.float64)[0]
    scaled = transforms.CenteredSimilarity2DTransform(origin * target_space_scale, (0.0, 0.0), transform.angle,
                                                      target_space_scale / source_space_scale)
    if transform.MappedBoundingBox is not None:
        scaled.MappedBoundingBox = nornir_imageregistration.Rectangle.scale_on_origin(transform.MappedBoundingBox,
                                                                                      source_space_scale)
    return scaled


def _get_scaled_transform_for_tile(
        tile: nornir_imageregistration.tile.Tile,
        source_space_scale: float,
        target_space_scale: float) -> nornir_imageregistration.ITransform:
    """Return a scaled transform, reusing the per-assemble cache when active."""
    if source_space_scale == 1.0 and target_space_scale == 1.0:
        return tile.Transform

    cache = _scaled_transform_assemble_cache
    if cache is not None:
        key = (tile.ID, *_scale_key(source_space_scale, target_space_scale))
        cached = cache.get(key)
        if cached is not None:
            return cached
        scaled = _build_scaled_transform(tile.Transform, source_space_scale, target_space_scale)
        cache[key] = scaled
        return scaled

    return _build_scaled_transform(tile.Transform, source_space_scale, target_space_scale)


def _assemble_output_dtype(mosaic_tileset: nornir_imageregistration.MosaicTileset) -> DTypeLike:
    """Dtype for the assembled canvas: first tile's image dtype.

    Serial and threaded assembly already used ``tiles_list[0].Image.dtype``.
    Parallel used ``default_image_dtype()``, so the same mosaic could assemble to
    float16 via the pool path and float32 (or whatever the tile holds) via the
    others when tiles carry in-memory arrays (#112). Path-loaded tiles already
    load as ``default_image_dtype()``, so this stays a no-op for that case.

    A tile that cannot be read is passed over for the next one: the assembly reports it with every other failed
    tile (AssembleTileError). When no tile can be read, AssembleTileError lists them all here.
    """
    if len(mosaic_tileset) == 0:
        raise ValueError("Mosaic Tileset has no tiles.")
    failures: list[tuple[str, str]] = []
    for tile in mosaic_tileset.values():
        try:
            return tile.Image.dtype
        except OSError as e:
            failures.append((str(tile.ImagePath), f'Unable to read tile {tile.ImagePath}: {e}'))
    raise nornir_imageregistration.AssembleTileError(failures)


def TilesToImage(mosaic_tileset: nornir_imageregistration.MosaicTileset,
                 TargetRegion: nornir_imageregistration.Rectangle | List[float] | None = None,
                 target_space_scale: float | None = None,
                 use_cp: bool = False) -> Tuple[NDArray | None, NDArray | None]:
    """
    Generate an image of the TargetRegion.
    :param MosaicTileset mosaic_tileset: Tileset to assemble
    :param tuple TargetRegion: (MinX, MinY, Width, Height) or Rectangle class.  Specifies the SourceSpace to render from
    :param float target_space_scale: Scalar for the target space coordinates.  Used to downsample or upsample the output image.  Changes the coordinates of the target space control points of the transform. 
    :param use_cp: use CuPy library for GPU processing
    """

    if target_space_scale is not None and target_space_scale > 1.0:
        raise ValueError(
            "It isn't impossible this is what the caller requests, but this value expands the resulting image beyond full resolution of the transform.")

    # logger = logging.getLogger(__name__ + '.TilesToImage')
    source_space_scale = 1.0 / mosaic_tileset.image_to_source_space_scale
    if target_space_scale is None:
        target_space_scale = source_space_scale

    distanceImage = None
    original_fixed_rect_floats = None

    if TargetRegion is not None:
        if isinstance(TargetRegion, nornir_imageregistration.Rectangle):
            original_fixed_rect_floats = TargetRegion
        else:
            original_fixed_rect_floats = nornir_imageregistration.Rectangle.CreateFromPointAndArea(
                (TargetRegion[0], TargetRegion[1]),
                (TargetRegion[2] - TargetRegion[0], TargetRegion[3] - TargetRegion[1]))
    else:
        # We could use mosaic_tileset.TargetBoundingBox, but for mosaic-to-volume
        # transforms the non-zero origin is important, so we always use an origin
        # of 0, 0 and the max coordinates of the target bounding box
        # original_fixed_rect_floats = mosaic_tileset.TargetBoundingBox #Breaks mosaic-to-volume image assembly
        original_fixed_rect_floats = nornir_imageregistration.Rectangle.CreateFromPointAndArea((0, 0),
                                                                                               mosaic_tileset.TargetBoundingBox.TopRight)

    targetRect = nornir_imageregistration.Rectangle.SafeRound(original_fixed_rect_floats)
    scaled_targetRect = nornir_imageregistration.Rectangle.scale_on_origin(original_fixed_rect_floats,
                                                                           target_space_scale)
    scaled_targetRect = nornir_imageregistration.Rectangle.SafeRound(scaled_targetRect)

    output_dtype = _assemble_output_dtype(mosaic_tileset)

    (fullImage, fullImageZbuffer) = __CreateOutputBufferForArea(int(scaled_targetRect.Height), int(scaled_targetRect.Width),
                                                                dtype=output_dtype)

    work_items: List[Tuple[nornir_imageregistration.tile.Tile, nornir_imageregistration.Rectangle]] = []
    for tile in mosaic_tileset.values():
        region_to_render = nornir_imageregistration.Rectangle.Intersect(targetRect, tile.TargetSpaceBoundingBox)
        if region_to_render is not None and region_to_render.Area > 0:
            work_items.append((tile, region_to_render))

    prefetch_enabled = _assemble_prefetch_enabled()
    prefetch_executor: ThreadPoolExecutor | None = None
    prefetch_futures: dict[int, Future[None]] = {}
    if prefetch_enabled and work_items:
        prefetch_executor = nornir_pools.InstrumentedThreadPoolExecutor('assemble-prefetch', max_workers=_PREFETCH_WORKERS)

        def _schedule_prefetch(index: int) -> None:
            if index >= len(work_items) or index in prefetch_futures:
                return
            tile_to_load = work_items[index][0]
            prefetch_futures[index] = prefetch_executor.submit(_prefetch_tile_image, tile_to_load)

        for prefetch_index in range(min(_PREFETCH_DEPTH, len(work_items))):
            _schedule_prefetch(prefetch_index)

    failures: list[tuple[str, str]] = []
    try:
        with _scaled_transform_cache_scope():
            for work_index, (tile, regionToRender) in enumerate(work_items):
                if prefetch_enabled and prefetch_executor is not None:
                    pending = prefetch_futures.pop(work_index, None)
                    if pending is not None:
                        pending.result()
                    _schedule_prefetch(work_index + _PREFETCH_DEPTH)

                global distance_image_cache
                distanceImage = distance_image_cache.KeepGetOrCreate(distanceImage, tile.ImageSize)  # type: ignore[arg-type]

                transformedImageData = TransformTile(tile, distanceImage, target_space_scale=target_space_scale,
                                                     TargetRegion=regionToRender, SingleThreadedInvoke=True)
                try:
                    transformed_image = transformedImageData.image
                    transformed_distance = transformedImageData.centerDistanceImage
                except ValueError:
                    prettyoutput.LogErr('Convert task failed: ' + str(transformedImageData))
                    if transformedImageData.errormsg is not None:
                        prettyoutput.LogErr(transformedImageData.errormsg)
                    failures.append((str(tile.ImagePath), str(transformedImageData.errormsg)))
                    continue

                CompositeOffset = (
                    transformedImageData.rendered_target_space_origin * transformedImageData.target_space_scale
                ) - scaled_targetRect.BottomLeft  # type: ignore[operator]
                CompositeOffset = CompositeOffset.astype(np.int64)

                CompositeImageWithZBuffer(fullImage, fullImageZbuffer,
                                          transformed_image, transformed_distance,
                                          CompositeOffset)

                del transformedImageData
    finally:
        if prefetch_executor is not None:
            prefetch_executor.shutdown(wait=True)

    if failures:
        raise nornir_imageregistration.AssembleTileError(failures)

    if isinstance(fullImage, np.memmap):
        xp = np
    else:
        xp = nornir_imageregistration.GetComputationModule()
    mask = xp.less(fullImageZbuffer, __MaxZBufferValue(fullImageZbuffer.dtype))
    del fullImageZbuffer

    fullImage = xp.maximum(fullImage, 0, out=fullImage)
    # Checking for > 1.0 makes sense for floating point images.  During the DM4 migration
    # I was getting images which used 0-255 values, and the 1.0 check set them to entirely black
    # fullImage[fullImage > 1.0] = 1.0

    if isinstance(fullImage, np.memmap):
        fullImage.flush()
    elif hasattr(fullImage, 'get'):
        fullImage = fullImage.get()
        if hasattr(mask, 'get'):
            mask = mask.get()

    return fullImage, mask


def _composite_transformed_tile_onto_canvas(
        transformedImageData: nornir_imageregistration.transformed_image_data.ITransformedImageData,
        fullImage: NDArray,
        fullImageZbuffer: NDArray,
        scaled_targetRect: nornir_imageregistration.Rectangle) -> str | None:
    """Composite one warped tile into the output accumulation buffers.

    :return: None when the tile was composited, else why it could not be (the caller fails the assembly).
    """
    if transformedImageData.errormsg is not None:
        prettyoutput.LogErr('Convert task failed: ' + str(transformedImageData))
        prettyoutput.LogErr(transformedImageData.errormsg)
        return transformedImageData.errormsg
    try:
        transformed_image = transformedImageData.image
        transformed_distance = transformedImageData.centerDistanceImage
    except ValueError as e:
        prettyoutput.LogErr('Convert task failed: ' + str(transformedImageData))
        if transformedImageData.errormsg is not None:
            prettyoutput.LogErr(transformedImageData.errormsg)
        return str(e)

    composite_offset = (
        transformedImageData.rendered_target_space_origin * transformedImageData.target_space_scale
    ) - scaled_targetRect.BottomLeft  # type: ignore[operator]
    composite_offset = composite_offset.astype(np.int64)

    CompositeImageWithZBuffer(fullImage, fullImageZbuffer,
                              transformed_image, transformed_distance,
                              composite_offset)
    return None


def _transform_tile_worker(
        tile: nornir_imageregistration.tile.Tile,
        region_to_render: nornir_imageregistration.Rectangle,
        target_space_scale: float,
) -> nornir_imageregistration.transformed_image_data.ITransformedImageData:
    """Run TransformTile in a worker thread (I/O + inverse + GPU warp under _gpu_warp_lock)."""
    with _distance_cache_lock:
        distance_image = distance_image_cache.KeepGetOrCreate(None, tile.ImageSize)  # type: ignore[arg-type]
    return TransformTile(tile, distance_image, target_space_scale=target_space_scale,
                         TargetRegion=region_to_render, SingleThreadedInvoke=True)


def TilesToImageThreaded(mosaic_tileset: nornir_imageregistration.MosaicTileset,
                         TargetRegion: nornir_imageregistration.Rectangle | List[float] | None = None,
                         target_space_scale: float | None = None,
                         use_cp: bool = False) -> Tuple[NDArray | None, NDArray | None]:
    """GPU-oriented assemble: thread-parallel per-tile pipeline with serialised GPU warps.

    Workers overlap disk I/O and CPU-side inverse-transform work while
    ``assemble._gpu_warp_lock`` serialises ``map_coordinates`` dispatches.
    Compositing into the shared output canvas is serialised by ``_composite_lock``.
    """
    if target_space_scale is not None and target_space_scale > 1.0:
        raise ValueError(
            "It isn't impossible this is what the caller requests, but this value expands the resulting image beyond full resolution of the transform.")

    source_space_scale = 1.0 / mosaic_tileset.image_to_source_space_scale
    if target_space_scale is None:
        target_space_scale = source_space_scale

    if TargetRegion is not None:
        if isinstance(TargetRegion, nornir_imageregistration.Rectangle):
            original_fixed_rect_floats = TargetRegion
        else:
            original_fixed_rect_floats = nornir_imageregistration.Rectangle.CreateFromPointAndArea(
                (TargetRegion[0], TargetRegion[1]),
                (TargetRegion[2] - TargetRegion[0], TargetRegion[3] - TargetRegion[1]))
    else:
        original_fixed_rect_floats = nornir_imageregistration.Rectangle.CreateFromPointAndArea(
            (0, 0), mosaic_tileset.TargetBoundingBox.TopRight)

    target_rect = nornir_imageregistration.Rectangle.SafeRound(original_fixed_rect_floats)
    scaled_target_rect = nornir_imageregistration.Rectangle.scale_on_origin(original_fixed_rect_floats,
                                                                            target_space_scale)
    scaled_target_rect = nornir_imageregistration.Rectangle.SafeRound(scaled_target_rect)

    output_dtype = _assemble_output_dtype(mosaic_tileset)

    full_image, full_image_zbuffer = __CreateOutputBufferForArea(
        int(scaled_target_rect.Height), int(scaled_target_rect.Width), dtype=output_dtype)

    work_items: List[Tuple[nornir_imageregistration.tile.Tile, nornir_imageregistration.Rectangle]] = []
    for tile in mosaic_tileset.values():
        region_to_render = nornir_imageregistration.Rectangle.Intersect(target_rect, tile.TargetSpaceBoundingBox)
        if region_to_render is not None and region_to_render.Area > 0:
            work_items.append((tile, region_to_render))

    with _scaled_transform_cache_scope():
        # Prime scaled transforms / InverseInterpolator on the main thread so
        # worker threads do not race on first-use transform state.
        for tile, _region in work_items:
            scaled_transform = _get_scaled_transform_for_tile(
                tile, source_space_scale, target_space_scale)
            if hasattr(scaled_transform, 'InverseInterpolator'):
                _ = scaled_transform.InverseInterpolator

        with nornir_pools.InstrumentedThreadPoolExecutor('assemble-transform', max_workers=_TRANSFORM_WORKERS) as transform_executor:
            # Composite in work_items order so z-buffer ties match serial
            # TilesToImage (as_completed is nondeterministic).
            #
            # Submit only a bounded window rather than every warp up front.
            # Submitting all of them meant each finished tile's warped image stayed
            # resident until its turn to composite arrived, so in-flight memory grew
            # with the tile count instead of the worker count: measured 23 of 24
            # tiles alive at once behind a slow first tile on an 8-worker pool.
            # Keeping roughly one queued warp per worker still saturates the pool.
            max_in_flight = _TRANSFORM_WORKERS * 2
            pending: Deque[tuple[nornir_imageregistration.tile.Tile, Future]] = deque()
            next_work_item = 0
            failures: list[tuple[str, str]] = []

            def _submit_next() -> None:
                nonlocal next_work_item
                tile, region = work_items[next_work_item]
                pending.append((tile, transform_executor.submit(
                    _transform_tile_worker, tile, region, target_space_scale)))
                next_work_item += 1

            while next_work_item < len(work_items) and len(pending) < max_in_flight:
                _submit_next()

            while pending:
                submitted_tile, future = pending.popleft()
                transformed_image_data = future.result()
                if next_work_item < len(work_items):
                    _submit_next()
                with _composite_lock:
                    failure = _composite_transformed_tile_onto_canvas(
                        transformed_image_data, full_image, full_image_zbuffer, scaled_target_rect)
                if failure is not None:
                    failures.append((str(submitted_tile.ImagePath), failure))
                transformed_image_data.Clear()
                del transformed_image_data

    if failures:
        raise nornir_imageregistration.AssembleTileError(failures)

    if isinstance(full_image, np.memmap):
        xp = np
    else:
        xp = nornir_imageregistration.GetComputationModule()
    mask = xp.less(full_image_zbuffer, __MaxZBufferValue(full_image_zbuffer.dtype))
    del full_image_zbuffer

    full_image = xp.maximum(full_image, 0, out=full_image)

    if isinstance(full_image, np.memmap):
        full_image.flush()
    elif hasattr(full_image, 'get'):
        full_image = full_image.get()
        if hasattr(mask, 'get'):
            mask = mask.get()

    return full_image, mask


_SPAWN_BOOTSTRAP_ERROR_TEXT = 'bootstrapping phase'


def _raise_if_missing_main_guard(e: RuntimeError) -> None:
    """Re-raise multiprocessing's bootstrapping RuntimeError with a message naming the ``__main__`` guard.

    Returns without raising for any other RuntimeError, so the caller re-raises it unchanged.
    """
    if _SPAWN_BOOTSTRAP_ERROR_TEXT not in str(e):
        return
    raise RuntimeError(
        'Assembling more than one tile starts a process pool, and with the spawn or forkserver start method '
        '(Windows, macOS, and Linux since Python 3.14) each worker '
        're-imports the calling script. Put the script\'s top-level code under '
        '`if __name__ == "__main__":` so the workers do not run it again.') from e


def TilesToImageParallel(mosaic_tileset: nornir_imageregistration.MosaicTileset,
                         TargetRegion: nornir_imageregistration.Rectangle | List[float] | None = None,
                         target_space_scale: float | None = None,
                         pool=None) -> Tuple[NDArray | None, NDArray | None]:
    """Assembles a set of transforms and imagepaths to a single image using parallel techniques.
    :param pool:
    :param MosaicTileset mosaic_tileset: Tileset to assemble
    :param tuple TargetRegion: (MinX, MinY, Width, Height) or Rectangle class.  Specifies the SourceSpace to render from
    :param float target_space_scale: Scalar for the target space coordinates.  Used to downsample or upsample the output image.  Changes the coordinates of the target space control points of the transform. 
    The source-space scale comes from ``mosaic_tileset.image_to_source_space_scale`` (the images' downsample
    factor, e.g. 4); when ``target_space_scale`` is None the output uses its inverse (e.g. 0.25).

    The warps run in a process pool. With the spawn or forkserver start method (Windows, macOS, and Linux since
    Python 3.14) every worker re-imports the calling script, so a script that calls this must put its top-level code
    under ``if __name__ == "__main__":``; without it nornir_pools raises ``MissingMainGuardError`` before any worker
    starts.
    """
    timer = nornir_shared.tasktimer.TaskTimer()

    timer.Start('Prep')

    logger = logging.getLogger('TilesToImageParallel')
    if pool is None:
        pool = nornir_pools.GetGlobalMultithreadingPool()

    if target_space_scale is not None and target_space_scale > 1.0:
        raise ValueError(
            "It isn't impossible this is what the caller requests, but a target_space_scale value > 1 expands the resulting image beyond full resolution of the transform.")

    source_space_scale = 1.0 / mosaic_tileset.image_to_source_space_scale
    if target_space_scale is None:
        target_space_scale = source_space_scale

    original_fixed_rect_floats = None

    if TargetRegion is not None:
        if isinstance(TargetRegion, nornir_imageregistration.Rectangle):
            original_fixed_rect_floats = TargetRegion
        else:
            original_fixed_rect_floats = nornir_imageregistration.Rectangle.CreateFromPointAndArea(
                (TargetRegion[0], TargetRegion[1]),
                (TargetRegion[2] - TargetRegion[0], TargetRegion[3] - TargetRegion[1]))
    else:
        # We could use mosaic_tileset.TargetBoundingBox, but for mosaic-to-volume
        # transforms the non-zero origin is important, so we always use an origin
        # of 0, 0 and the max coordinates of the target bounding box
        # original_fixed_rect_floats = mosaic_tileset.TargetBoundingBox #Breaks mosaic-to-volume image assembly
        original_fixed_rect_floats = nornir_imageregistration.Rectangle.CreateFromPointAndArea((0, 0),
                                                                                               mosaic_tileset.TargetBoundingBox.TopRight)

    targetRect = nornir_imageregistration.Rectangle.SafeRound(original_fixed_rect_floats)
    scaled_targetRect = nornir_imageregistration.Rectangle.scale_on_origin(original_fixed_rect_floats,
                                                                           target_space_scale)
    scaled_targetRect = nornir_imageregistration.Rectangle.SafeRound(scaled_targetRect)
    #    targetRect = original_fixed_rect_floats#nornir_imageregistration.Rectangle.scale_on_origin(scaled_targetRect, 1.0 / target_space_scale)

    output_dtype = _assemble_output_dtype(mosaic_tileset)
    (fullImage, fullImageZbuffer) = __CreateOutputBufferForArea(int(scaled_targetRect.Height), int(scaled_targetRect.Width),
                                                                dtype=output_dtype)

    timer.End('Prep')
    timer.Start('Task Queuing')
    timer.Start('Task Execution')
    max_in_flight = max(2, multiprocessing.cpu_count() * 2)
    pending: Deque = deque()
    work_items: List[Tuple[nornir_imageregistration.tile.Tile, nornir_imageregistration.Rectangle]] = []
    for tile in mosaic_tileset.values():
        regionToRender = nornir_imageregistration.Rectangle.Intersect(targetRect, tile.TargetSpaceBoundingBox)
        if regionToRender is None or regionToRender.Area == 0:
            continue
        work_items.append((tile, regionToRender))

    next_work_item = 0

    def _submit_next() -> None:
        nonlocal next_work_item
        tile, regionToRender = work_items[next_work_item]
        task = pool.add_task(
            f"TransformTile {tile.ImagePath}",
            TransformTile, tile=tile,
            distanceImage=None,
            target_space_scale=target_space_scale, TargetRegion=regionToRender,
            SingleThreadedInvoke=False)
        pending.append((tile, task))
        next_work_item += 1

    try:
        # The first add_task starts the process pool.
        while next_work_item < len(work_items) and len(pending) < max_in_flight:
            _submit_next()
    except RuntimeError as e:
        _raise_if_missing_main_guard(e)
        raise
    timer.End('Task Queuing')
    logger.info('All warps queued, integrating results into final image')

    # Composite in submission order so z-buffer ties match serial TilesToImage
    # (completion-order drain previously made seam pixels order-dependent; #241).
    failures: list[tuple[str, str]] = []
    while pending:
        submitted_tile, task = pending.popleft()
        transformed_image_data = task.wait_return()
        if next_work_item < len(work_items):
            _submit_next()
        failure = __AddTransformedTileTaskToComposite(
            task, transformed_image_data, fullImage, fullImageZbuffer, scaled_targetRect)
        if failure is not None:
            failures.append((str(submitted_tile.ImagePath), failure))
        if transformed_image_data is not None:
            transformed_image_data.Clear()
        del transformed_image_data

    timer.End('Task Execution')
    if failures:
        raise nornir_imageregistration.AssembleTileError(failures)
    logger.info('Final image complete, building mask')

    mask = np.less(fullImageZbuffer, __MaxZBufferValue(fullImageZbuffer.dtype))
    del fullImageZbuffer

    # fullImage = np.clip(fullImage, 0, 1.0, out=fullImage)
    fullImage = np.maximum(fullImage, 0, out=fullImage)
    # Checking for > 1.0 makes sense for floating point images.  During the DM4 migration
    # I was getting images which used 0-255 values, and the 1.0 check set them to entirely black
    # fullImage[fullImage > 1.0] = 1.0

    logger.info('Assemble complete')

    if isinstance(fullImage, np.memmap):
        fullImage.flush()

    return fullImage, mask


def __AddTransformedTileTaskToComposite(task,
                                        transformedImageData: nornir_imageregistration.transformed_image_data_temp_files.TransformedImageDataViaTempFile,
                                        fullImage: NDArray,
                                        fullImageZBuffer: NDArray,
                                        scaled_target_rect: nornir_imageregistration.Rectangle | None = None) -> str | None:
    """Composite one worker's warped tile into the output buffers.

    :return: None when the tile was composited or could not be placed on the canvas (logged), else why the tile
        could not be read or warped (the caller fails the assembly).
    """
    if transformedImageData is None:
        # logger = logging.getLogger('TilesToImageParallel')
        prettyoutput.LogErr('Convert task failed: ' + str(transformedImageData))
        return 'the warp task returned no result'

    try:
        transformed_image = transformedImageData.image
        transformed_distance = transformedImageData.centerDistanceImage
    except ValueError as e:
        prettyoutput.LogErr('Convert task failed: ' + str(transformedImageData))
        if transformedImageData.errormsg is not None:
            prettyoutput.LogErr(transformedImageData.errormsg)
        return str(e)

    # The output buffer (fullImage/fullImageZBuffer) is always numpy. CuPy tile
    # results must be moved back to host before compositing.
    if hasattr(transformed_image, 'get'):
        transformed_image = transformed_image.get()
    if hasattr(transformed_distance, 'get'):
        transformed_distance = transformed_distance.get()

    CompositeOffset = (
                              transformedImageData.rendered_target_space_origin * transformedImageData.target_space_scale) - scaled_target_rect.BottomLeft  # type: ignore[union-attr]
    CompositeOffset = CompositeOffset.astype(np.int32)

    try:
        CompositeImageWithZBuffer(fullImage, fullImageZBuffer,
                                  transformed_image, transformed_distance,
                                  CompositeOffset)
    except ValueError as e:
        # This is frustrating and usually indicates the input transform passed to assemble mapped to negative coordinates.
        # logger = logging.getLogger('TilesToImageParallel')
        prettyoutput.LogErr(f'Could not add tile to composite: {transformedImageData}\n{e}')
        pass

    return


def __CreateScalableTransformCopy(transform):
    if not isinstance(transform, nornir_imageregistration.transforms.ITransform):
        raise ValueError("Expected transform to be an ITransform type")

    if isinstance(transform, nornir_imageregistration.transforms.ITransformScaling):
        return copy.deepcopy(transform)

    raise ValueError("Transform does not support ITransformScaling and does not have a hand-coded mapping here")


def TransformTile(tile: nornir_imageregistration.Tile,
                  distanceImage: NDArray | None = None,
                  target_space_scale: float | None = None,
                  TargetRegion: nornir_imageregistration.Rectangle | Tuple[float] | NDArray | None = None,
                  SingleThreadedInvoke: bool = False) -> nornir_imageregistration.transformed_image_data.ITransformedImageData:
    """
       Transform the passed image.  DistanceImage is an existing image recording the distance to the center of the
       image for each pixel.  target_space_scale is used when the image size does not match the image size encoded in the
       transform.  A scale will be calculated in this case and if it does not match the required scale the tile will 
       not be transformed.
get_space_scale: Optional pre-calculated scalar to apply to the transforms target space control points.  If None the scale is calculated based on the difference
                                   between input image size and the image size of the transform. i.e.  If the source_space is downsampled by 4 then the target_space will be downsampled to match
       :param tile:
       :param SingleThreadedInvoke:
       :param use_cp: use CuPy library for GPU processing
       :param TargetRegion: [MinY MinX MaxY MaxX] If specified only the specified region is populated.  Otherwise transform the entire image.'''
    """

    TargetRegionRect = None
    if TargetRegion is not None:
        if isinstance(TargetRegion, nornir_imageregistration.Rectangle):
            TargetRegionRect = TargetRegion.copy()
        elif isinstance(TargetRegion, Iterable):
            TargetRegionRect = nornir_imageregistration.Rectangle.CreateFromBounds(TargetRegion)  # type: ignore[arg-type]
    else:
        TargetRegion = tile.TargetSpaceBoundingBox
        TargetRegionRect = TargetRegion

    del TargetRegion

    nornir_imageregistration.spatial.RaiseValueErrorOnInvalidBounds(TargetRegionRect)

    # if not os.path.exists(imagefullpath):
    #    return nornir_imageregistration.transformed_image_data.TransformedImageData(errorMsg='Tile does not exist ' + imagefullpath)

    # if isinstance(transform, meshwithrbffallback.MeshWithRBFFallback):
    # Don't bother mapping points falling outside the defined boundaries because we won't have image data for it
    #   transform = triangulation.Triangulation(transform.points)
    source_image = None
    try:
        # warpedImage = nornir_imageregistration.ImageParamToImageArray(tile.Image, dtype=np.float32)
        source_image = tile.Image
    except IOError as e:
        # Keep the OS error: a tile that exists can fail to read (ENOMEM, EIO), and "does not exist" misled.
        return nornir_imageregistration.transformed_image_data.TransformedImageDataError(
            error_msg=f'Unable to read tile {tile.ImagePath}: {e}')
    except ValueError as ve:
        return nornir_imageregistration.transformed_image_data.TransformedImageDataError(error_msg=f'{ve}')

    source_image = nornir_imageregistration.ForceGrayscale(source_image)

    # Automatically scale the transform if the input image shape does not match the transform bounds
    source_space_scale = 1.0 / tile.image_to_source_space_scale  # Pass tile to this function and use the image_to_source_space attribute  #tiles.__DetermineTransformScale(transform, warpedImage.shape)

    if target_space_scale is None:
        target_space_scale = source_space_scale

    ########## Scale the transform output to fit the input image coordspace ####
    transform = _get_scaled_transform_for_tile(tile, source_space_scale, target_space_scale)

    ############################################################################

    if target_space_scale != 1.0:
        # TargetRegion = np.array(TargetRegion) * target_space_scale
        Scaled_TargetRegionRect = nornir_imageregistration.Rectangle.scale_on_origin(TargetRegionRect,
                                                                                     target_space_scale)
        Scaled_rounded_TargetRegionRect = nornir_imageregistration.Rectangle.SnapRound(Scaled_TargetRegionRect)
    else:
        Scaled_TargetRegionRect = TargetRegionRect
        Scaled_rounded_TargetRegionRect = nornir_imageregistration.Rectangle.SnapRound(TargetRegionRect)

    (target_width, target_height, target_minX, target_minY) = (Scaled_rounded_TargetRegionRect.Width,
                                                               Scaled_rounded_TargetRegionRect.Height,
                                                               Scaled_rounded_TargetRegionRect.MinX,
                                                               Scaled_rounded_TargetRegionRect.MinY)

    target_width = int(target_width)
    target_height = int(target_height)
    target_minX = int(target_minX)
    target_minY = int(target_minY)

    # if TargetRegion is None:
    #     TargetRegion = nornir_imageregistration.Rectangle.SafeRound(tile.TargetSpaceBoundingBox)
    #     Scaled_TargetRegionRect = nornir_imageregistration.Rectangle.scale_on_origin(tile.TargetSpaceBoundingBox, target_space_scale)
    #     Scaled_TargetRegionRect = nornir_imageregistration.Rectangle.SafeRound(Scaled_TargetRegionRect)
    #
    #     width = Scaled_TargetRegionRect.Width
    #     height = Scaled_TargetRegionRect.Height

    # if TargetRegion is None:
    #     if hasattr(transform, 'FixedBoundingBox'):
    #         width = transform.FixedBoundingBox.Width
    #         height = transform.FixedBoundingBox.Height
    #
    #         TargetRegionRect = transform.FixedBoundingBox
    #         TargetRegionRect = nornir_imageregistration.Rectangle.SafeRound(TargetRegionRect)
    #         Scaled_TargetRegionRect = TargetRegionRect
    #
    #         (minY, minX, maxY, maxX) = TargetRegionRect.ToTuple()
    #     else:
    #         width = warpedImage.shape[1]
    #         height = warpedImage.shape[0]
    #         TargetRegionRect = nornir_imageregistration.Rectangle.CreateFromPointAndArea((0,0), warpedImage.shape)
    #         Scaled_TargetRegionRect = TargetRegionRect
    # else:
    #     assert(len(TargetRegion) == 4)
    #     (minY, minX, maxY, maxX) = Scaled_TargetRegionRect.ToTuple()
    #     height = maxY - minY
    #     width = maxX - minX

    # Round up to the nearest integer value
    # height = np.ceil(height)
    # width = np.ceil(width)
    global distance_image_cache
    distanceImage = distance_image_cache.KeepGetOrCreate(distanceImage, source_image.shape[0:2])

    _distance_cval = float(__MaxZBufferValue(np.float16))

    (fixedImage, centerDistanceImage) = assemble.SourceImageToTargetSpace(  # type: ignore[assignment]
        transform,
        [source_image, distanceImage],
        output_botleft=(target_minY, target_minX),
        output_area=(target_height, target_width),
        cval=[0, _distance_cval],
        extrapolate=_assemble_grid_extrapolate(),
        return_shared_memory=False,
        warp_whole_source=True,  # identical pixels whatever region or strip width the tile is assembled into
    )

    source_image_dtype = source_image.dtype
    del source_image
    del distanceImage

    metadata = nornir_imageregistration.transformed_image_data.TransformedTileMetadata.from_scaled_target_origin(
        source_space_scale, target_space_scale, target_minY, target_minX)
    return nornir_imageregistration.transformed_image_data_temp_files.TransformedImageDataViaTempFile.Create(
        fixedImage,  # type: ignore[arg-type]
        centerDistanceImage,  # type: ignore[arg-type]
        transform,
        metadata,
        SingleThreadedInvoke=SingleThreadedInvoke)


if __name__ == '__main__':
    pass
