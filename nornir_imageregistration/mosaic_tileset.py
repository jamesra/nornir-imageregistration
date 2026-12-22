from __future__ import annotations
import collections
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
import copy
import logging
import os
import re
import time
import typing
from collections.abc import Sequence

import numpy as np

import nornir_imageregistration
import nornir_shared.tasktimer
from nornir_shared import prettyoutput

from nornir_imageregistration import Rectangle, RectLike
from nornir_imageregistration.env_flags import env_is_truthy
import nornir_pools

logger = logging.getLogger(__name__)

# Threads decoding tile images ahead of the strips that need them (PNG decode releases the GIL).
# PROVISIONAL: chosen by eye, never measured. A decode-rate sweep (1, 2, 4, 8 threads) on one real section would settle it.
_PREFETCH_WORKERS = 4

# Strips assembling at once. On CuPy one: concurrent GPU canvases near-fill VRAM on large sections (RPC3 601 measured
# about 22 GB). On NumPy two overlap AssembleImage with ImageToTilesGenerator (peak RAM about 2x a strip).
_CUPY_STRIP_WORKERS = 1
_NUMPY_STRIP_WORKERS = 2

# Strips beyond the assembling window whose tile images are decoded ahead, on CuPy; NumPy decodes on demand.
# PROVISIONAL: section 11 (400 tiles, 134 Mpx) held 2.15 GiB at 2, 2.07 at 1 and 1.93 at 0, in 18.8, 15.9 and 15.3 s,
# so prefetch gave nothing on a warm local copy; the NAS case it was made for is unmeasured.
_CUPY_PREFETCH_STRIPS = 2

# A CuPy strip that runs out of device memory is retried after this process returns its cached blocks, once per
# wait. Several assembly processes can share one GPU and each CuPy pool keeps its peak, so the memory is often free
# a little later; the waits give another process time to finish its strip. After the last wait the error is raised.
_GPU_OOM_RETRY_WAITS_S: tuple[float, ...] = (5.0, 30.0, 120.0)

# Largest strip canvas, in pixels, assembled on the GPU. A strip's GPU memory grows with its area: on RC2 section 11
# (2026-12-22, CuPy pool after the first strip) 33.6 Mpx held 0.67 GiB, 134 Mpx 1.55 GiB and 537 Mpx 8.66 GiB. The host
# estimate (EstimateMaxTempImageArea) caps at 512 Mpx from RAM alone, so eight AssembleTiles lanes on one 24 GB card
# could not all fit: 64% of RC3-v2 sections (139 of 218 in 24 h) fell back to NumPy, 66 of them at once because the
# strip needed more than the pool's limit. Strips this size are not slower (section 22, 34.5k tiles: 981 s at 512 Mpx,
# 850 s at 134 Mpx) and tiles are identical whatever the strip width (d4d0449). 400 tiles of section 11 held 1.9-2.2 GiB
# at 134 Mpx and 1.0-1.1 GiB at 67 and 34 Mpx (build2 8 lanes: 134 Mpx with a 3 GiB floor oversubscribed the card),
# in the same time, so 67 Mpx.
# PROVISIONAL: one section (RC2 11, run 2026-12-22); a second section of a different tile size would settle it.
GPU_STRIP_AREA_PX = 67_108_864
# GPU bytes per strip pixel to budget against a CuPy pool limit: measured 12-21 (section 11, pool bytes / strip
# pixels at 34, 134 and 537 Mpx), rounded up. PROVISIONAL: one section.
GPU_STRIP_BYTES_PER_PX = 24


def gpu_strip_area_px(requested_area: float, pool_limit_bytes: int = 0) -> float:
    """The strip area to assemble on the GPU: the requested area, at most ``GPU_STRIP_AREA_PX`` and at most what
    ``pool_limit_bytes`` (a CuPy pool limit; 0 means none set) holds at ``GPU_STRIP_BYTES_PER_PX``."""
    area = min(requested_area, GPU_STRIP_AREA_PX)
    if pool_limit_bytes > 0:
        area = min(area, pool_limit_bytes / GPU_STRIP_BYTES_PER_PX)
    return area


# CuPy's pool OutOfMemoryError text when a limit is set (CuPy 14: "Out of memory allocating N bytes
# (allocated so far: M bytes, limit set to: L bytes).").
_POOL_LIMIT_OOM = re.compile(r'allocating ([\d,]+) bytes \(allocated so far: [\d,]+ bytes, limit set to: ([\d,]+) bytes\)')


def _request_exceeds_pool_limit(exc: BaseException) -> bool:
    """True if *exc* is the CuPy pool refusing one allocation larger than the pool's own limit.

    No wait can make room for it, so the strip is not retried (RC3 AssembleTiles on build2, 2026-12-10: a 981 MB
    strip against a 512 MB cap spent about 155 s in the retries before the NumPy fallback). An allocation that only
    passes the limit together with what is already allocated is still retried: dropping the decoded tiles frees some.
    """
    match = _POOL_LIMIT_OOM.search(str(exc))
    if match is None:
        return False
    size, limit = (int(g.replace(',', '')) for g in match.groups())
    return 0 < limit < size


def _is_gpu_out_of_memory(exc: BaseException) -> bool:
    """True for a CUDA allocation failure: CuPy's OutOfMemoryError, a cuFFT/cuBLAS/CUDA allocation error, or Thrust.

    Thrust (CuPy's sort, hence ``cupy.median``) allocates outside the CuPy pool and raises a plain
    ``MemoryError: std::bad_alloc`` (RC1 StosBrute on srv, 2026-11-21, from ImageStats.Create).
    """
    out_of_memory_error = getattr(getattr(getattr(nornir_imageregistration.cp, 'cuda', None), 'memory', None),
                                  'OutOfMemoryError', None)
    if isinstance(out_of_memory_error, type) and isinstance(exc, out_of_memory_error):
        return True
    text = str(exc)
    if isinstance(exc, MemoryError) and 'bad_alloc' in text:
        return True
    return any(marker in text for marker in ('out of memory', 'CUFFT_ALLOC_FAILED', 'cudaErrorMemoryAllocation',
                                             'CUBLAS_STATUS_ALLOC_FAILED'))


def _assemble_serial_gpu_enabled() -> bool:
    """Return True when CuPy should use serial TilesToImage instead of threaded."""
    return env_is_truthy('NORNIR_ASSEMBLE_SERIAL_GPU')


def tile_id_from_filename(path: str, default: int) -> int:
    """Return an int tile ID from the basename stem, or default if not numeric."""
    try:
        filename_root, _ = os.path.splitext(os.path.basename(path))
        return int(filename_root)
    except (ValueError, TypeError):
        return default


def CreateFromMosaic(mosaic: str | nornir_imageregistration.mosaic.Mosaic, image_folder: str,
                     image_to_source_space_scale: float, tile_value_scale: float | None = None,
                     tile_shading: Sequence[float] | None = None) -> MosaicTileset:
    """
    :param mosaic: The mosaic we are pulling transforms and image filenames from
    :param tile_value_scale: Fixed divisor for integer tile pixels (see :class:`Tile`); None divides by the dtype's maximum
    :param tile_shading: With tile_value_scale, the section's shade field every tile is divided by (normalized
        ``tile_shading`` coefficients; see :class:`Tile`). None, the default, applies none.
    :param image_to_source_space_scale: Multiplier from image pixel coordinates to the transform's source space
    coordinates.  It is the image's downsample factor, so it is >= 1: if downsampled-by-4 images are used and the
    transform is at full resolution, as is customary, this value is 4 (not 0.25).
    """

    if mosaic is None:
        raise ValueError("mosaic parameter must not be None")

    if image_to_source_space_scale is None:
        raise ValueError("image_to_source_space_scale parameter must not be None")

    if isinstance(mosaic, str):
        mosaic = nornir_imageregistration.mosaic.Mosaic.LoadFromMosaicFile(mosaic)
    elif not isinstance(mosaic, nornir_imageregistration.mosaic.Mosaic):
        raise ValueError("mosaic must be a file path or a Mosaic object")

    obj = MosaicTileset(image_to_source_space_scale=image_to_source_space_scale)
    for i, item in enumerate(mosaic.ImageToTransform.items()):
        filename = item[0]
        transfrom = item[1]

        tile_number = tile_id_from_filename(filename, i)

        if image_folder is not None:
            filename = os.path.join(image_folder, filename)

        if not os.path.exists(filename):
            log = logging.getLogger(__name__ + ".Create")
            log.error("Missing tile: " + filename)
            continue

        tile = nornir_imageregistration.tile.Tile(transfrom, filename,
                                                  image_to_source_space_scale=image_to_source_space_scale,
                                                  ID=tile_number, value_scale=tile_value_scale,
                                                  shading=tile_shading)
        obj[tile_number] = tile

    return obj


def Create(transforms, imagepaths, image_to_source_space_scale: float) -> MosaicTileset:
    """
    :param transforms:
    :param imagepaths:
    :param image_to_source_space_scale: The images' downsample factor relative to the transforms' source space
    (>= 1; 4 for downsampled-by-4 images with full-resolution transforms).  See :func:`CreateFromMosaic`.
    """

    obj = MosaicTileset(image_to_source_space_scale=image_to_source_space_scale)
    for i, t in enumerate(transforms):

        if not os.path.exists(imagepaths[i]):
            log = logging.getLogger(__name__ + ".Create")
            log.error("Missing tile: " + imagepaths[i])
            continue

        filename = imagepaths[i]
        tile_number = tile_id_from_filename(filename, i)

        tile = nornir_imageregistration.tile.Tile(t, imagepaths[i],
                                                  image_to_source_space_scale=image_to_source_space_scale,
                                                  ID=tile_number)
        obj[tile_number] = tile

    return obj


class MosaicTileset(typing.Dict[int, nornir_imageregistration.Tile]):
    """
    A MosaicTileset represents a set of transforms and images at a specific
    resolution.  It is a dictionary where each tile has a unique ID.
    A MosaicTileset can be used to arrange or assemble tiles
    into mosaics at specific resolutions
    """
    _source_space_bounding_box: nornir_imageregistration.Rectangle | None = None
    _target_space_bounding_box: nornir_imageregistration.Rectangle | None = None
    _image_to_source_space_scale: float

    def __init__(self, image_to_source_space_scale: float):
        super().__init__()
        if image_to_source_space_scale is None:
            raise ValueError("image_to_source_space_scale is None")

        if image_to_source_space_scale < 1:
            raise ValueError(
                "This might be OK... but images are almost always downsampled.  This exception was added to migrate from old code to this class because at that time all scalars were positive.  For example a downsampled by 4 image must have coordinates multiplied by 4 to match the full-res source space of the transform.")

        self._image_to_source_space_scale = image_to_source_space_scale

    @property
    def image_to_source_space_scale(self) -> float:
        return self._image_to_source_space_scale

    @property
    def MappedBoundingBox(self) -> nornir_imageregistration.Rectangle:
        DeprecationWarning("MappedBoundingBox")
        return self.SourceBoundingBox

    @property
    def SourceBoundingBox(self) -> nornir_imageregistration.Rectangle:
        """
        The bounding box of the transform in source space
        """
        if self._source_space_bounding_box is not None:
            return self._source_space_bounding_box

        if len(self) == 0:
            raise ValueError(f"No transforms in {self.__class__}")

        transforms = self.values()
        self._source_space_bounding_box = nornir_imageregistration.Rectangle.Union(
            [t.SourceSpaceBoundingBox for t in transforms])
        return self._source_space_bounding_box

    @property
    def FixedBoundingBox(self) -> nornir_imageregistration.Rectangle:
        DeprecationWarning("FixedBoundingBox")
        return self.TargetBoundingBox

    @property
    def TargetBoundingBox(self) -> nornir_imageregistration.Rectangle:
        """
        The bounding box of the transform in target space
        """
        if self._target_space_bounding_box is not None:
            return self._target_space_bounding_box

        if len(self) == 0:
            raise ValueError(f'No transforms in {self.__class__}')

        transforms = self.values()
        self._target_space_bounding_box = nornir_imageregistration.Rectangle.Union(
            [t.TargetSpaceBoundingBox for t in transforms])
        return self._target_space_bounding_box

    @property
    def FixedBoundingBoxWidth(self) -> float:
        return self.TargetBoundingBox.Width

    @property
    def FixedBoundingBoxHeight(self) -> float:
        return self.TargetBoundingBox.Height

    @property
    def MappedBoundingBoxWidth(self) -> float:
        return self.SourceBoundingBox.Width

    @property
    def MappedBoundingBoxHeight(self) -> float:
        return self.SourceBoundingBox.Height

    def TargetSpaceIntersections(self, rect: RectLike | Rectangle):
        """
        :returns: tiles that intersect the provided rectangle in target space
        """
        tile_bbox_list = [(t, t.TargetSpaceBoundingBox) for t in self.values()]
        rset = nornir_imageregistration.RectangleSet.Create([bbox for (t, bbox) in tile_bbox_list])
        intersections = rset.Intersect(rect)

        return [tile_bbox_list[i][0] for i in intersections]

    def SourceSpaceIntersections(self, rect: RectLike | Rectangle):
        """
        :returns: tiles that intersect the provided rectangle in source space
        """
        tile_bbox_list = [(t, t.SourceSpaceBoundingBox) for t in self.values()]
        rset = nornir_imageregistration.RectangleSet.Create([bbox for (t, bbox) in tile_bbox_list])
        intersections = rset.Intersect(rect)

        return [tile_bbox_list[i][0] for i in intersections]

    def CalculateGridDimensions(self, tile_dims: tuple[int, int], expected_scale=1):
        """
        :param tuple tile_dims: (Height, Width) of tiles we are dividing the mosaic into
        :param float expected_scale: The scale factor applied to the mosaic before dividing it into tiles, default is 1
        """
        tile_dims_arr = np.asarray(tile_dims, dtype=np.int64)
        scaled_fixed_bounding_box_shape = np.ceil(self.TargetBoundingBox.shape / (1 / expected_scale)).astype(np.int64,
                                                                                                              copy=False)
        return nornir_imageregistration.TileGridShape(scaled_fixed_bounding_box_shape, tile_size=tile_dims_arr)

    def TranslateToZeroOrigin(self):
        """Translate the origin to zero if needed.
        :return: True if translation was required.  False if the mosaic was already at zero
        """

        current_origin = self.TargetBoundingBox.BottomLeft
        if np.array_equal(current_origin, np.array((0, 0), dtype=current_origin.dtype)):
            return self

        # OK, walk each tile and adjust the bounding box
        self.TranslateTargetSpace(-current_origin)
        assert (np.array_equal(self.TargetBoundingBox.BottomLeft, np.array((0, 0), dtype=current_origin.dtype)))
        return self

    def TranslateTargetSpace(self, offset):
        """
        Adjust our target space coordinates by the provided offset.
        Often used to adjust a set of tiles so the target space bounding box has
        an origin at (0,0) for image generation
        """

        for tile in self.values():
            tile.TranslateTargetSpace(offset)

        if self._target_space_bounding_box is not None:
            self._target_space_bounding_box = nornir_imageregistration.Rectangle.translate(
                self._target_space_bounding_box, offset)

    def AssembleImage(self, FixedRegion: nornir_imageregistration.Rectangle | None = None,
                      target_space_scale: float | None = None) -> np.typing.NDArray:
        """Create a single image of the mosaic for the requested region.

        On the CPU (NumPy) backend, tile warps are dispatched in parallel via
        ``TilesToImageParallel`` (multiprocess pool) whenever the tileset has more than
        one tile. CUDA initialization is deferred until CuPy is selected so fork-based
        workers do not inherit a broken GPU context.
        On the GPU (CuPy) backend, ``TilesToImageThreaded`` overlaps per-tile CPU
        inverse-transform work while ``map_coordinates`` stays serialized by the GPU
        warp lock. Set ``NORNIR_ASSEMBLE_SERIAL_GPU=1`` to fall back to serial
        ``TilesToImage``.

        The CPU path's process pool re-imports the calling script in every worker with the spawn or forkserver start
        method (Windows, macOS, and Linux since Python 3.14), so a script that calls this must put its top-level code
        under ``if __name__ == "__main__":``; without it nornir_pools raises ``MissingMainGuardError`` before any
        worker starts.

        :param FixedRegion: Rectangle bounding the region to assemble in target space.
        :param target_space_scale: Scalar for target space; used to downsample the output.
        """
        use_cp = nornir_imageregistration.GetActiveComputationLib() == nornir_imageregistration.ComputationLib.cupy

        if not FixedRegion is None:
            nornir_imageregistration.spatial.RaiseValueErrorOnInvalidBounds(FixedRegion)

        tilesPathList = sorted(self)

        if not use_cp and len(tilesPathList) > 1:
            return nornir_imageregistration.assemble_tiles.TilesToImageParallel(self,  # type: ignore[return-value]
                                                                                pool=None,
                                                                                TargetRegion=FixedRegion,
                                                                                target_space_scale=target_space_scale)
        if use_cp and not _assemble_serial_gpu_enabled() and len(tilesPathList) > 1:
            return nornir_imageregistration.assemble_tiles.TilesToImageThreaded(self,  # type: ignore[return-value]
                                                                                TargetRegion=FixedRegion,
                                                                                target_space_scale=target_space_scale)
        return nornir_imageregistration.assemble_tiles.TilesToImage(self,  # type: ignore[return-value]
                                                                    TargetRegion=FixedRegion,
                                                                    target_space_scale=target_space_scale)

    def GenerateOptimizedTiles(self, tile_dims=None, max_temp_image_area=None,
                               target_space_scale=None,
                               source_space_scale=None,
                               prefetch_strips=None):
        """
        Divides the mosaic into a grid of smaller non-overlapping tiles.  Yields each tile along with their coordinates in the grid.

        The mosaic is assembled in strips of columns from left to right.  A tile's image is loaded ``prefetch_strips``
        strips before the strip that first needs it, and released after the last strip that covers it.
        :param int prefetch_strips: How many strips beyond those being assembled to decode tile images for.  None
            prefetches two strips when this process caches decoded images (CuPy) and none when the assembly decodes
            tiles in worker processes (CPU), where a prefetch would decode every tile twice.
        :param max_temp_image_area:
        :param tuple tile_dims: Size of the optimized tiles
        :param float target_space_scale: Scalar for target space, used to adjust size of assembled image
        :param float source_space_scale: Optimization parameter, eliminates need for function to compare input images with transform boundaries to determine scale
        """

        # TODO: Optimize how we search for transforms that overlap the working_image for small working image sizes
        if tile_dims is None:
            tile_dims = (512, 512)

        tile_dims = np.asarray(tile_dims)

        if source_space_scale is None:
            source_space_scale = self.image_to_source_space_scale  # nornir_imageregistration.tileset.MostCommonScalar(self._TransformsSortedByKey(), self.CreateTilesPathList(tilesPath))

        if target_space_scale is None:
            target_space_scale = source_space_scale

        scaled_tile_dims = tile_dims / target_space_scale  # tile_dims * ( 1 / target_space_scale), The dimensions of the tile if assembled at full-resolution

        mosaic_fixed_bounding_box = self.TargetBoundingBox
        if not np.array_equal(mosaic_fixed_bounding_box.BottomLeft, np.asarray((0, 0))):
            self.TranslateToZeroOrigin()
            mosaic_fixed_bounding_box = self.TargetBoundingBox

        grid_dims = nornir_imageregistration.TileGridShape(mosaic_fixed_bounding_box.shape * target_space_scale,
                                                           tile_size=tile_dims)

        # Lets build long vertical columns.  Figure out how many columns we can assemble at a time
        scaled_mosaic_fixed_bounding_box_shape = grid_dims * tile_dims

        if max_temp_image_area is None:
            max_temp_image_area = mosaic_fixed_bounding_box.Area

        use_cp = nornir_imageregistration.GetActiveComputationLib() == nornir_imageregistration.ComputationLib.cupy
        if use_cp:
            max_temp_image_area = gpu_strip_area_px(
                max_temp_image_area, int(nornir_imageregistration.cp.get_default_memory_pool().get_limit()))

        template_image_shape = None  # Shape of the image we will assemble at each step
        template_image_grid_dims = None  # Dimensions of tiles contained within each working_image
        if max_temp_image_area >= np.prod(scaled_mosaic_fixed_bounding_box_shape):
            template_image_shape = mosaic_fixed_bounding_box.shape
            template_image_grid_dims = grid_dims
        else:
            num_rows = grid_dims[0]
            max_column_width = max_temp_image_area / scaled_mosaic_fixed_bounding_box_shape[0]
            num_columns = int(np.floor(max_column_width / tile_dims[1]))
            if num_columns < 1:
                num_columns = 1

            template_image_grid_dims = np.asarray((num_rows, num_columns))
            template_image_shape = template_image_grid_dims * scaled_tile_dims

        working_image_origin = mosaic_fixed_bounding_box.BottomLeft
        if working_image_origin[0] != 0 or working_image_origin[1] != 0:
            raise ValueError(f"Expected working_image_origin of (0,0) for assemble {working_image_origin}")

        task_timer = nornir_shared.tasktimer.TaskTimer()
        skipped_empty_strips = 0
        skipped_empty_cells = 0
        yielded_tiles = 0
        expected_tile_count = int(np.prod(grid_dims))

        # Overlap next-column AssembleImage with ImageToTilesGenerator on CPU
        # (peak RAM ≈ 2× strip). Keep serial strips on CuPy — concurrent GPU
        # canvases near-fill VRAM on large sections (RPC3 601 measured ~22 GB).
        strip_workers = _CUPY_STRIP_WORKERS if use_cp else _NUMPY_STRIP_WORKERS

        # Strip regions are cheap metadata; the assembled strips are not (RC2 1240: ~1.5 GB each, 60 strips).
        # Submit lazily so at most strip_workers strips are assembling while one is being sliced, and consume them in
        # order. Submitting every strip up front kept every finished strip alive in its Future until the generator
        # ended, and an early exit (an exception or a closed generator) then waited for the whole section to assemble.
        strips = []
        # Strips are consumed left to right. A tile is only needed up to the last strip that covers it; its decoded
        # image is released after that strip is assembled. Tile.Image caches for the life of the tile, so without this a
        # CuPy run holds every tile of the section on the GPU (RC1_Crush 197: 974 tiles x 4080^2 x 2 B = 32 GB on 24 GB).
        last_strip_of_tile: dict[int, tuple[int, nornir_imageregistration.tile.Tile]] = {}
        tiles_of_strip: list[list[nornir_imageregistration.tile.Tile]] = []
        iColumn = 0
        while iColumn < grid_dims[1]:
            origin = (0, iColumn * scaled_tile_dims[1]) + working_image_origin

            working_image_shape = template_image_shape.copy() \
                if hasattr(template_image_shape, 'copy') else np.asarray(template_image_shape).copy()
            working_image_grid_dims = template_image_grid_dims.copy() \
                if hasattr(template_image_grid_dims, 'copy') else np.asarray(template_image_grid_dims).copy()
            # If we are on the final column don't make it larger than necessary
            if working_image_grid_dims[1] + iColumn > grid_dims[1]:
                working_image_grid_dims[1] = grid_dims[1] - iColumn
                working_image_shape[1] = working_image_grid_dims[1] * scaled_tile_dims[1]
                assert (working_image_shape[1] > 0)

            fixed_region = nornir_imageregistration.Rectangle.CreateFromPointAndArea(origin, working_image_shape)  # type: ignore[arg-type]

            covering_tiles = self.TargetSpaceIntersections(fixed_region)
            if len(covering_tiles) == 0:
                skipped_empty_strips += 1
                skipped_empty_cells += int(np.prod(working_image_grid_dims))
            else:
                strips.append((iColumn, working_image_grid_dims, fixed_region))
                tiles_of_strip.append(list(covering_tiles))
                for covering_tile in covering_tiles:
                    last_strip_of_tile[id(covering_tile)] = (len(strips) - 1, covering_tile)

            iColumn += working_image_grid_dims[1]

        tiles_ending_in_strip: dict[int, list[nornir_imageregistration.tile.Tile]] = collections.defaultdict(list)
        for strip_number, covering_tile in last_strip_of_tile.values():
            tiles_ending_in_strip[strip_number].append(covering_tile)
        del last_strip_of_tile

        if prefetch_strips is None:
            prefetch_strips = _CUPY_PREFETCH_STRIPS if use_cp else 0

        pending: collections.deque = collections.deque()
        prefetch_futures: collections.deque = collections.deque()
        next_strip = 0
        consumed_strips = 0
        prefetched_through = 0  # strips below this index have had their tile images requested

        def prefetch_tile(tile: nornir_imageregistration.tile.Tile) -> None:
            """Decode a tile ahead of its strip; a failure here resurfaces when the assembly loads the tile itself."""
            try:
                _ = tile.Image
            except Exception as exc:
                # A full shared GPU is routine here (the strip retries and the NumPy fallback handle it): no traceback.
                if _is_gpu_out_of_memory(exc):
                    logger.debug("Prefetch of a tile image ran out of GPU memory; the assembly will retry: %s", exc)
                else:
                    logger.debug("Prefetch of a tile image failed; the assembly will retry", exc_info=True)

        try:
            with nornir_pools.InstrumentedThreadPoolExecutor('mosaic-strips', max_workers=strip_workers) as executor,                 nornir_pools.InstrumentedThreadPoolExecutor('mosaic-prefetch', max_workers=_PREFETCH_WORKERS) as prefetcher:
                def prefetch_ahead() -> None:
                    """Request the images of every tile in the strips up to ``prefetch_strips`` past the assembly window."""
                    nonlocal prefetched_through
                    if prefetch_strips <= 0:
                        return
                    limit = min(len(strips), next_strip + prefetch_strips)
                    while prefetched_through < limit:
                        for tile in tiles_of_strip[prefetched_through]:
                            if tile._image is None:
                                prefetch_futures.append(prefetcher.submit(prefetch_tile, tile))
                        prefetched_through += 1
                    while prefetch_futures and prefetch_futures[0].done():
                        prefetch_futures.popleft()

                def fill_window() -> None:
                    """Submit strips until strip_workers are pending."""
                    nonlocal next_strip
                    while next_strip < len(strips) and len(pending) < strip_workers:
                        column, strip_grid_dims, region = strips[next_strip]
                        pending.append((executor.submit(self.AssembleImage, FixedRegion=region,
                                                        target_space_scale=target_space_scale),
                                        column, strip_grid_dims))
                        next_strip += 1

                try:
                    while next_strip < len(strips) or pending:
                        fill_window()
                        prefetch_ahead()

                        task, iColumn, working_image_grid_dims = pending.popleft()
                        oom_retries = 0
                        while True:
                            try:
                                working_image, working_mask = task.result()
                                break
                            except Exception as exc:
                                if not use_cp or not _is_gpu_out_of_memory(exc) \
                                        or oom_retries >= len(_GPU_OOM_RETRY_WAITS_S):
                                    raise
                                if _request_exceeds_pool_limit(exc):
                                    logger.warning("GPU strip at column %d needs more than the CuPy pool's limit; "
                                                   "not retrying it (%s)", iColumn, exc)
                                    raise
                            # CuPy strips assemble one at a time, so nothing else of this process is on the GPU but
                            # the decoded tile images. Stop prefetching, drop every decoded image (the strip reloads
                            # what it needs), return the cached blocks, wait, and assemble the strip again.
                            wait_s = _GPU_OOM_RETRY_WAITS_S[oom_retries]
                            oom_retries += 1
                            prefetch_strips = 0
                            for prefetch_future in prefetch_futures:
                                prefetch_future.cancel()
                            concurrent.futures.wait(list(prefetch_futures))
                            prefetch_futures.clear()
                            for strip_tiles in tiles_of_strip[consumed_strips:]:
                                for strip_tile in strip_tiles:
                                    strip_tile.ReleaseLoadedImage()
                            nornir_imageregistration.ReleaseCupyMemoryPools()
                            logger.warning(
                                "GPU out of memory assembling strip at column %d; released cached GPU memory and "
                                "stopped prefetching, retry %d of %d in %.0f s",
                                iColumn, oom_retries, len(_GPU_OOM_RETRY_WAITS_S), wait_s)
                            time.sleep(wait_s)
                            task = executor.submit(self.AssembleImage, FixedRegion=strips[consumed_strips][2],
                                                   target_space_scale=target_space_scale)
                        del task
                        # No later strip covers these tiles, and this strip is assembled: free their images.
                        for finished_tile in tiles_ending_in_strip.pop(consumed_strips, ()):
                            finished_tile.ReleaseLoadedImage()
                        consumed_strips += 1
                        expected_cells_in_strip = int(np.prod(working_image_grid_dims))

                        fill_window()  # keep the next strips assembling while this one is sliced and saved
                        prefetch_ahead()

                        task_timer.Start(
                            f'Slice tiles, column {iColumn} of {grid_dims[1] - 1 // working_image_grid_dims[1]}')

                        strip_yielded = 0
                        for tile_entry in nornir_imageregistration.ImageToTilesGenerator(
                                source_image=working_image,
                                tile_size=tile_dims,
                                grid_shape=working_image_grid_dims,
                                coord_offset=(0, iColumn),
                                coverage_mask=working_mask):
                            strip_yielded += 1
                            yielded_tiles += 1
                            yield tile_entry

                        skipped_empty_cells += expected_cells_in_strip - strip_yielded
                        task_timer.End(
                            f'Slice tiles, column {iColumn} of {grid_dims[1] - 1 // working_image_grid_dims[1]}')
                        del working_image
                        del working_mask
                finally:
                    # On an exception or a closed generator, do not assemble strips nobody will read
                    for task, _, _ in pending:
                        task.cancel()
                    pending.clear()
                    for prefetch_future in prefetch_futures:
                        prefetch_future.cancel()
                    prefetch_futures.clear()
        finally:
            # Both pools have stopped, so nothing can decode another image. An early exit leaves the images of strips
            # nobody consumed; a normal run has released them all.
            for unreleased in tiles_of_strip[consumed_strips:]:
                for tile in unreleased:
                    tile.ReleaseLoadedImage()

        if skipped_empty_strips > 0 or skipped_empty_cells > 0:
            prettyoutput.Log(
                f"Optimized tileset: skipped {skipped_empty_strips} empty column strip(s), "
                f"{skipped_empty_cells} empty cell(s); wrote {yielded_tiles} of {expected_tile_count} grid cells")

        return

    def ArrangeTilesWithTranslate(self,
                                  config: nornir_imageregistration.settings.TranslateSettings,
                                  report: nornir_imageregistration.translate_report.TranslateReport | None = None):
        """Translate the tiles into a seamless mosaic.

        :param report: If given, filled with how the layout was assembled, including a check of
            every join between tile groups on the final positions.
        """

        # We don't need to sort, but it makes debugging easier, and I suspect ensuring tiles are registered in the same order may increase reproducability
        (layout, tiles) = nornir_imageregistration.TranslateTiles2(self, config=config, report=report)
        translated = layout.ToMosaicTileset(tiles)  # type: ignore[union-attr]
        if report is not None:
            report.check_joins(translated, min_overlap=config.min_overlap,
                               exclude_diagonal_overlaps=config.exclude_diagonal_overlaps)
        return translated

    def RefineLayout(self):

        # We don't need to sort, but it makes debugging easier, and I suspect ensuring tiles are registered in the same order may increase reproducability
        refined_mosaic = nornir_imageregistration.RefineGridMosaic(self, image_source=None)
        return refined_mosaic

    def ToMosaic(self):
        """Return a mosaic object for this mosaic set"""
        output = {}
        for (ID, tile) in self.items():
            output[os.path.basename(tile.ImagePath or "")] = copy.deepcopy(tile.Transform)

        return nornir_imageregistration.Mosaic(output)

    def SaveMosaic(self, output_path):
        created_mosaic = self.ToMosaic()
        created_mosaic.SaveToMosaicFile(output_path)
