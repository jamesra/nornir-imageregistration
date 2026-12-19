"""Generate tileset image pyramid levels and manage temp paths for tiles.

Created on Sep 10, 2019. The network implementation
of these functions copies the images locally and writes the output locally before
moving it to the final output directory.  This saves trips over the network as
we build the pyramid, which tends to be slow for sometimes hundreds of thousands
of small files.  This also helps the image I/O, which at this time is implemented
by pillow as lots of small I/O requests against the image file.
"""
from collections.abc import Callable, Iterable, Sequence, Set as AbstractSet
from concurrent.futures import ThreadPoolExecutor, as_completed
import concurrent.futures
import functools
import io
import logging
import re
import threading

from PIL import Image
from PIL.PngImagePlugin import PngInfo
import numpy

# Disable decompression bomb protection since we are dealing with huge images on purpose
Image.MAX_IMAGE_PIXELS = None
import os
import enum
import errno
import shutil
import nornir_pools
import nornir_shared.files
from nornir_imageregistration import io_retry
import nornir_imageregistration.temporaryfiles as temporaryfiles
from nornir_imageregistration.exceptions import MissingTilesetInputError, as_missing_tileset_error
from nornir_imageregistration.noise_crush import PNG_COMPRESS_LEVEL, PNG_TEXT_KEY, CrushParams, counts_for_resampling, \
    level_chunk_text, resize_counts_to_codes

logger = logging.getLogger(__name__)

_GRID_TILE_COORD_PATTERNS: dict[tuple[str, str], re.Pattern[str]] = {}



class Quadrant(enum.IntEnum):
    """An enum describing quadrants"""
    TopLeft = 1
    TopRight = 2
    BottomLeft = 3
    BottomRight = 4


# import nornir_shared.prettyoutput as prettyoutput


def _grid_tile_coord_pattern(file_prefix: str, file_postfix: str) -> re.Pattern[str]:
    """Return a compiled regex that extracts X/Y from a grid tile filename."""
    key = (file_prefix, file_postfix)
    pattern = _GRID_TILE_COORD_PATTERNS.get(key)
    if pattern is None:
        pattern = re.compile(
            rf"{re.escape(file_prefix)}X(\d+)_Y(\d+){re.escape(file_postfix)}$"
        )
        _GRID_TILE_COORD_PATTERNS[key] = pattern
    return pattern


def parse_grid_tile_xy(filename: str, file_prefix: str, file_postfix: str) -> tuple[int, int] | None:
    """Return (X, Y) grid coordinates parsed from a tile filename."""
    match = _grid_tile_coord_pattern(file_prefix, file_postfix).match(os.path.basename(filename))
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def list_directory_names(directory: str) -> list[str]:
    """File names in a directory from one listing (one round trip, not a stat per tile); empty if it does not exist."""
    def _list() -> list[str]:
        with os.scandir(directory) as entries:
            return [entry.name for entry in entries]

    try:
        return _scan_with_retry(_list, directory)
    except FileNotFoundError:
        return []


def _scan_with_retry[T](scan: Callable[[], T], directory: str) -> T:
    """Run a directory listing, retrying the transient errors a busy CIFS share gives (EAGAIN on storage2, RC3-v2
    0100 AssembleTiles, 2026-12-10), with the same bounded backoff as tile writes."""
    return io_retry.call_with_io_retry(scan, io_retry.WRITE_ATTEMPTS, io_retry.WRITE_BASE_DELAY,
                                       f'listing {directory}')


def list_grid_tile_coords(directory: str, file_prefix: str, file_postfix: str) -> set[tuple[int, int]]:
    """Return the set of (X, Y) coordinates for tile files in a directory."""
    def _scan() -> set[tuple[int, int]]:
        coords: set[tuple[int, int]] = set()
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.is_file():
                    continue
                parsed = parse_grid_tile_xy(entry.name, file_prefix, file_postfix)
                if parsed is not None:
                    coords.add(parsed)
        return coords

    try:
        return _scan_with_retry(_scan, directory)
    except FileNotFoundError:
        return set()


def expected_parent_coords_from_source(
    source_directory: str, file_prefix: str, file_postfix: str,
) -> set[tuple[int, int]]:
    """Return parent (X, Y) coordinates required at the next pyramid level."""
    child_coords = list_grid_tile_coords(source_directory, file_prefix, file_postfix)
    return {(x // 2, y // 2) for x, y in child_coords}


def find_missing_lineage_parent_tiles(
    source_directory: str,
    dest_directory: str,
    file_prefix: str,
    file_postfix: str,
) -> list[tuple[int, int]]:
    """Return sorted parent coordinates that should exist in dest but do not."""
    expected = expected_parent_coords_from_source(source_directory, file_prefix, file_postfix)
    actual = list_grid_tile_coords(dest_directory, file_prefix, file_postfix)
    return sorted(expected - actual)


def _read_tile_bytes(path: str) -> bytes | None:
    """A tile file's bytes in one read, or None when it does not exist (an absent quadrant at the mosaic's edge).

    Transient share errors (``nornir_shared.files.TRANSIENT_READ_ERRNOS``, EMFILE when the SMB server is out of open
    handles among them) are retried, and if they persist they propagate: a quadrant the share refused is not empty
    space, and treating it as absent would write a tile with a black quarter (RC1_Crush 322, build2, 2026-12-10). A
    stat first (``os.path.isfile``) is not used: it opens a handle on CIFS too and reports a refusal as "no file".
    Other errors (a directory, no permission) also read as absent, as before.
    """
    def read() -> bytes:
        """Read the whole file."""
        with open(path, 'rb') as f:
            return f.read()

    try:
        return nornir_shared.files.retry_transient_read(read, path)
    except OSError as e:
        if e.errno in nornir_shared.files.TRANSIENT_READ_ERRNOS:
            raise
        return None


def _copy_source_tile_local(src: str, dst: str) -> None:
    """Copy a present source tile into the local cache, with network retries."""
    if not os.path.isfile(src):
        return
    if os.path.isfile(dst) and not nornir_shared.files.IsOutdated(src, dst):
        return
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(parent, exist_ok=True)
    nornir_shared.files.copy_file(src, dst)


def ClearTempDirectories(level_paths: Sequence[str] | None) -> None:
    """Delete temporary directories used to generate pyramid levels. Returns None."""

    if level_paths is None:
        return

    if len(level_paths) == 0:
        return

    temp_dir = temporaryfiles.gettempdir()

    pool = nornir_pools.GetGlobalThreadPool()
    for level_path in level_paths:
        LevelDir = os.path.join(temp_dir, os.path.basename(level_path))
        pool.add_task("Remove temp directory {0}".format(LevelDir), nornir_shared.files.rmtree, LevelDir,
                      ignore_errors=True)

    pool.wait_completion()


def GetTempPathForTile(fullpath: str):
    """Return the temporary directory path for a tile given its full path."""
    LevelDir = os.path.basename(os.path.dirname(fullpath))
    return os.path.join(temporaryfiles.gettempdir(), LevelDir)


def GetTempDirForLevelDir(fullpath: str):
    """Return the temporary level directory path for a tileset level given its full path."""
    return os.path.join(temporaryfiles.gettempdir(), os.path.basename(fullpath))


@functools.lru_cache(maxsize=16)
def _max_code_of_crush_chunk(chunk_json: str) -> int:
    """Top code of a ``nornir_crush`` chunk; a level's tiles share one chunk, so it is parsed once, not per tile."""
    return CrushParams.from_json(chunk_json).max_code


@functools.lru_cache(maxsize=16)
def _params_of_crush_chunk(chunk_json: str) -> CrushParams:
    """Parameters of a ``nornir_crush`` chunk, parsed once per level rather than per tile."""
    return CrushParams.from_json(chunk_json)


class TileMemoryCache:
    """Encoded tiles (PNG file bytes) of one pyramid level held in RAM, keyed by file name.

    The next level reads its inputs from here instead of from a local temp directory.  Encoded bytes are kept rather than
    decoded images: a crushed 512x512 tile is about 73 KB encoded against 256 KB decoded.
    """

    _tiles: dict[str, bytes]
    _lock: threading.Lock
    _nbytes: int

    def __init__(self) -> None:
        self._tiles = {}
        self._lock = threading.Lock()
        self._nbytes = 0

    def put(self, name: str, data: bytes) -> None:
        """Store a tile, replacing any tile of the same name."""
        with self._lock:
            old = self._tiles.get(name)
            if old is not None:
                self._nbytes -= len(old)
            self._tiles[name] = data
            self._nbytes += len(data)

    def get(self, name: str) -> bytes | None:
        """Return a tile's bytes, or None when it is not held."""
        return self._tiles.get(name)

    def discard(self, name: str) -> None:
        """Release a tile once the next level has consumed it."""
        with self._lock:
            old = self._tiles.pop(name, None)
            if old is not None:
                self._nbytes -= len(old)

    def clear(self) -> None:
        """Release every tile."""
        with self._lock:
            self._tiles.clear()
            self._nbytes = 0

    @property
    def nbytes(self) -> int:
        """Total bytes of the tiles held."""
        return self._nbytes

    def __len__(self) -> int:
        return len(self._tiles)


def copy_tile_to_destination(local_tile: str | bytes, destination: str) -> None:
    """Copy a locally built tile (a path, or the encoded bytes) to its final path; a missing destination directory is
    reported as a tileset error."""
    try:
        if isinstance(local_tile, bytes):
            nornir_shared.files.write_file_bytes(destination, local_tile)
        else:
            nornir_shared.files.copy_file(local_tile, destination)
    except MissingTilesetInputError:
        raise
    except (FileNotFoundError, OSError) as e:
        if isinstance(e, FileNotFoundError) or e.errno == errno.ENOENT:
            dest_dir = os.path.dirname(destination)
            missing_paths = [dest_dir] if dest_dir else []
            raise as_missing_tileset_error(
                destination, missing_paths, e, for_output=True) from e
        raise


def CreateOneTilesetTileWithPillowOverNetwork(TileDims: tuple[int, int],
                                              TopLeft: str, TopRight: str,
                                              BottomLeft: str, BottomRight: str,
                                              OutputFileFullPath: str,
                                              temp_input_dir: str | None,
                                              output_level_temp_dir: str | None,
                                              executor: ThreadPoolExecutor | None = None,
                                              move_to_destination: Callable[[str, str], None] | None = None,
                                              source_tile_names: AbstractSet[str] | None = None,
                                              memory_inputs: TileMemoryCache | None = None,
                                              memory_outputs: TileMemoryCache | None = None,
                                              crush_params: CrushParams | None = None):
    """Copy files to a local temp directory before access to improve IO over the network since Pillow tends to issue lots
       of small IO calls instead of reading the entire file.
       The temporary files are not removed so the next tileset level can utilize the local data.
       
       Use ClearTempDirectories to clean up the temporary data

       The temporary and output directories are assumed to exist.  If they do not exist, an exception will be raised.

       Do not use the temporary local cache if the local input cached files exist.  If they do not, use the remote files
       and write the output to the temp cache for the next level.

       :param input_level_temp_dir: Input temporary directory.  If passed, it is assumed the directory exists
       :param output_level_temp_dir: Output temporary directory.  If passed, it is assumed the directory exists
       :param move_to_destination: Called with (local tile, final path) in place of copying the tile to the output
           directory in this thread.  The caller owns the transfer (it must finish it, and report its errors, before
           it treats the level as complete) so the build is not paced by the network.  The local tile stays in place
           for the next level to read.
       :param source_tile_names: File names present in the source level directory, from one directory listing.  Lets
           the existence of an input be answered without a stat on the share per tile.
       :param memory_inputs: Encoded tiles of the finer level held in RAM.  An input found here is used in preference to
           the local file and released once the output tile is built.
       :param memory_outputs: When given, the output tile is encoded to memory, stored here for the next level and handed
           to ``move_to_destination`` as bytes; nothing is written to the local output directory.
       :param crush_params: The output level's quantization (``noise_crush.level_params``) for crushed tiles; see
           :func:`CreateOneTilesetTileWithPillow`.
       """

    should_cleanup_executor = executor is None
    if executor is None:
        executor = nornir_pools.InstrumentedThreadPoolExecutor('tileset')

    try:
        LevelDir = os.path.basename(os.path.dirname(TopLeft))
        if temp_input_dir is not None:
            temp_level_input_dir = temp_input_dir
            input_temp_dir_exists = True
        else:
            input_temp_dir_exists = False

        if output_level_temp_dir is None:
            output_level_dir = os.path.basename(os.path.dirname(OutputFileFullPath))
            temp_output_dir = os.path.join(temporaryfiles.gettempdir(), output_level_dir)
        else:
            temp_output_dir = output_level_temp_dir
 

        TopLeftBase = os.path.basename(TopLeft)
        TopRightBase = os.path.basename(TopRight)
        BottomLeftBase = os.path.basename(BottomLeft)
        BottomRightBase = os.path.basename(BottomRight)

        source_paths = (TopLeft, TopRight, BottomLeft, BottomRight)

        # Each input comes from the local copy of the finer level when it is there, otherwise from the source level.
        # The local copy is the one this process wrote a moment ago, and a missing local input falls back to the
        # source: the cache directory exists but is missing a tile's inputs whenever a level is rebuilt after an
        # interrupted run, because the previous run consumed and deleted the cached inputs it had already used (#256).
        # Nothing is statted on the share for an input that is local, and none is copied back from it: that staging was
        # 60% of level 2's samples on RC1_Crush 200, all of it per-file metadata and copies of tiles already on local disk.
        # A tile held in memory (memory_inputs) is preferred over the local file, and is released once consumed.
        input_names = (TopLeftBase, TopRightBase, BottomLeftBase, BottomRightBase)
        local_inputs: list[str | None] = []
        memory_input_names: list[str] = []
        chosen_paths: list[str | bytes] = []
        for base, source_path in zip(input_names, source_paths):
            held = memory_inputs.get(base) if memory_inputs is not None else None
            cached_path = os.path.join(temp_level_input_dir, base) if input_temp_dir_exists else None
            if held is not None:
                local_inputs.append(None)
                memory_input_names.append(base)
                chosen_paths.append(held)
            elif cached_path is not None and os.path.exists(cached_path):
                local_inputs.append(cached_path)
                chosen_paths.append(cached_path)
            else:
                local_inputs.append(None)
                chosen_paths.append(source_path)
        use_temp_dir = any(path is not None for path in local_inputs)
        temp_TopLeft, temp_TopRight, temp_BottomLeft, temp_BottomRight = chosen_paths
        if source_tile_names is None:
            any_source_exists = any(isinstance(path, bytes) or os.path.isfile(path) for path in chosen_paths)
        else:
            any_source_exists = any(local is not None or base in memory_input_names or base in source_tile_names
                                    for local, base in zip(local_inputs, input_names))

        outputbase = os.path.basename(OutputFileFullPath)
        temp_output = os.path.join(temp_output_dir, outputbase)

        built: list[bytes] = []
        if memory_outputs is not None:
            CreateOneTilesetTileWithPillow(TileDims, temp_TopLeft, temp_TopRight, temp_BottomLeft, temp_BottomRight,
                                           OutputFileFullPath, executor=executor, output_sink=built.append,
                                           crush_params=crush_params)
            tile_written = bool(built)
        else:
            CreateOneTilesetTileWithPillow(TileDims, temp_TopLeft, temp_TopRight, temp_BottomLeft, temp_BottomRight,
                                           temp_output, executor=executor, crush_params=crush_params)
            tile_written = os.path.exists(temp_output)

        if not tile_written:
            if any_source_exists:
                existing_sources = [path for path in source_paths if os.path.isfile(path)]
                logger.warning(
                    "Pyramid tile not written although source tiles exist: output=%s sources=%s",
                    OutputFileFullPath,
                    existing_sources,
                )
            return

        # Hand the tile to the next level, then to the destination.  Without a mover, copy synchronously so we do not
        # queue unbounded CIFS copies on the shared executor.
        if memory_outputs is not None:
            memory_outputs.put(outputbase, built[0])
            to_move: str | bytes = built[0]
        else:
            to_move = temp_output
        if move_to_destination is None:
            copy_tile_to_destination(to_move, OutputFileFullPath)
        else:
            move_to_destination(to_move, OutputFileFullPath)

        if memory_inputs is not None:
            for name in memory_input_names:
                memory_inputs.discard(name)

        # Remove the input because this function is used to generate levels, and once we generate the next level we don't need the source level
        if use_temp_dir:
            def remove_temp_file(temp_file: str):
                """Remove a temporary file, ignoring errors if it does not exist."""
                try:
                    os.remove(temp_file)
                except IOError as e:
                    # prettyoutput.Log(f"Error removing temporary file {temp_file}: {e}")
                    pass

            remove_tasks = executor.map(remove_temp_file, [path for path in local_inputs if path is not None])
            for _ in remove_tasks:
                pass

            try:
                if temp_input_dir is not None:
                    os.rmdir(temp_input_dir)
            except IOError:
                pass

    except Exception as e:
        raise
    finally:
        if should_cleanup_executor:
            executor.shutdown(wait=True)


def CreateOneTilesetTileWithPillow(TileDims: tuple[int, int], TopLeft: str | bytes, TopRight: str | bytes,
                                   BottomLeft: str | bytes,
                                   BottomRight: str | bytes,
                                   OutputFileFullPath: str,
                                   executor: ThreadPoolExecutor | None = None,
                                   output_sink: Callable[[bytes], None] | None = None,
                                   crush_params: CrushParams | None = None):
    """Create a single tile by merging four tiles from a higher resolution and downsampling
    :param TileDims: (Height, Width) of tiles
    :param TopLeft: Path to top-left tile, or its encoded bytes
    :param TopRight: Path to top-right tile, or its encoded bytes
    :param BottomLeft: Path to bottom-left tile, or its encoded bytes
    :param BottomRight: Path to bottom-right tile, or its encoded bytes
    :param OutputFileFullPath: Path to save the output tile
    :param output_sink: When given, the encoded output tile is passed to it and nothing is written to
        OutputFileFullPath, which then only names the tile in messages.
    :param crush_params: For crushed tiles, the output level's quantization (``noise_crush.level_params``): the
        sources are decoded to counts with their chunk's parameters, shrunk in float and quantized with these. None
        copies the codes through Lanczos (the output keeps the sources' chunk).
    """

    should_cleanup_executor = executor is None
    if executor is None:
        executor = nornir_pools.InstrumentedThreadPoolExecutor('tileset')

    try:
        TileSize = numpy.asarray((TileDims[1], TileDims[0]),
                                 dtype=numpy.int64)  # Pillow uses the opposite ordering of axis
        DoubleTileSize = TileSize * 2  # Double the size
        # Crushed tiles keep their codes through Lanczos; the output carries a source's nornir_crush chunk.
        # Every tile of a tileset has the section quanta with gain 1, so any source's chunk is the right one.
        crush_texts: list[str] = []
        quadrant_texts: dict[Quadrant, str] = {}  # each source's chunk, to decode it to counts (level rule)

        def load_and_validate_tile(tile_path: str | bytes, position: Quadrant) -> Image.Image | None:
            """
            Load a tile image and validate its size
            :param tile_path: Path to the tile image, or its encoded bytes
            :param position: Description of tile position for error messages
            :return: Loaded PIL Image or None if file is missing or unreadable
            """
            # Absent quadrants are normal at mosaic edges; only warn when a path exists
            # but cannot be decoded (handled after the parallel load).
            encoded = tile_path if isinstance(tile_path, bytes) else _read_tile_bytes(tile_path)
            if encoded is None:
                return None
            try:
                with Image.open(io.BytesIO(encoded)) as source:
                    source.load()
                    img = source.copy()  # an owned buffer, without a tobytes round trip (#189)
                    crush_text = getattr(source, 'text', {}).get(PNG_TEXT_KEY)
                if crush_text:
                    crush_texts.append(crush_text)
                    quadrant_texts[position] = crush_text
                if img.size[0] != TileSize[0] or img.size[1] != TileSize[1]:
                    raise ValueError(
                        f"Existing tile {tile_path} with size {img.size} does not match requested size {TileSize} at {position}")

                # Keep an owned buffer. fromarray may share memory with the ndarray.
                return img.copy()
            except OSError:
                return None

        # Dictionary mapping tile positions to their coordinates in the composite
        tile_positions = {
            Quadrant.TopLeft: ((0, 0), TopLeft),
            Quadrant.TopRight: ((TileSize[0], 0), TopRight),
            Quadrant.BottomLeft: ((0, TileSize[1]), BottomLeft),
            Quadrant.BottomRight: ((TileSize[0], TileSize[1]), BottomRight)
        }  # type: dict[Quadrant, tuple[tuple[int, int], str]]

        source_paths = (TopLeft, TopRight, BottomLeft, BottomRight)

        loaded_tiles: dict[Quadrant, Image.Image | None] = {}
        if all(isinstance(path, bytes) for path in source_paths):
            # Tiles held in memory need no I/O: decoding them here spares four thread-pool submissions per output tile.
            for quadrant, (_coords, path) in tile_positions.items():
                loaded_tiles[quadrant] = load_and_validate_tile(path, quadrant)
        else:
            load_futures = {
                executor.submit(load_and_validate_tile, path, quadrant): quadrant
                for quadrant, (_coords, path) in tile_positions.items()
            }
            for future in as_completed(load_futures):
                quadrant = load_futures[future]
                loaded_tiles[quadrant] = future.result()

        # A source that is present but did not load is not empty space. Only the sources that did not load are
        # checked for existence: a stat per source per output tile (a create on a share) is not needed when all load.
        failed_existing = [
            path if isinstance(path, str) else f'<{quadrant.name} tile held in memory>'
            for quadrant, (_coords, path) in tile_positions.items()
            if loaded_tiles.get(quadrant) is None and (isinstance(path, bytes) or os.path.isfile(path))
        ]

        imComposite = None
        for quadrant, (coords, _path) in tile_positions.items():
            img = loaded_tiles.get(quadrant)
            if img is None:
                continue
            if imComposite is None:
                imComposite = Image.new(img.mode, size=(int(DoubleTileSize[0]), int(DoubleTileSize[1])), color=0)
            imComposite.paste(img, box=coords)
            del img

        if failed_existing:
            # A present source that does not load is not empty space. Skipping it left the old tile in place, and the
            # level was then marked built and quantized under the level rule over November pixels (RC1_Crush, 255
            # sections, 2026-12-08). Fail the level, naming the tiles, as BuildTilePyramids does (8094279).
            existing_sources = [path for path in source_paths if isinstance(path, bytes) or os.path.isfile(path)]
            raise OSError(
                f"Pyramid tile {OutputFileFullPath} not built: {len(failed_existing)} of {len(existing_sources)} "
                f"source tile(s) present but unreadable: {failed_existing}")
        if imComposite is None:
            return

        resize_size = (int(TileSize[0]), int(TileSize[1]))  # Convert numpy array to tuple of ints
        if crush_texts and crush_params is not None:
            # Level rule (noise_crush.LEVEL_RULE): shrink in counts, quantize with this level's own parameters. Each
            # source is decoded with its own chunk: a level being rebuilt can still meet a local copy quantized the old
            # way. An absent quadrant is empty space, code 0, which decodes to the offset.
            first = _params_of_crush_chunk(crush_texts[0])
            counts = numpy.full((int(DoubleTileSize[1]), int(DoubleTileSize[0])), first.offset, dtype=numpy.float32)
            for quadrant, ((x0, y0), _path) in tile_positions.items():
                img = loaded_tiles.get(quadrant)
                if img is None:
                    continue
                text = quadrant_texts.get(quadrant)
                counts[y0:y0 + int(TileSize[1]), x0:x0 + int(TileSize[0])] = counts_for_resampling(
                    numpy.asarray(img), _params_of_crush_chunk(text) if text else first)
            imFinal = Image.fromarray(resize_counts_to_codes(counts, crush_params, resize_size))
            del counts
        else:
            imFinal = imComposite.resize(resize_size, resample=Image.Resampling.LANCZOS)  # type: ignore[union-attr]
        try:
            pnginfo = None
            if crush_texts and crush_params is not None:
                pnginfo = PngInfo()
                pnginfo.add_text(PNG_TEXT_KEY, level_chunk_text(crush_texts[0], crush_params))
            elif crush_texts:
                # Lanczos rings past the top code at sharp edges; codes above max_code do not exist.
                max_code = _max_code_of_crush_chunk(crush_texts[0])
                final_codes = numpy.asarray(imFinal)
                if final_codes.max() > max_code:
                    imFinal = Image.fromarray(numpy.minimum(final_codes, max_code).astype(final_codes.dtype))
                pnginfo = PngInfo()
                pnginfo.add_text(PNG_TEXT_KEY, crush_texts[0])
            # A file's format comes from its extension; a memory buffer has none, and pyramid tiles are PNG.
            save_target = io.BytesIO() if output_sink is not None else OutputFileFullPath
            save_format = {'format': 'PNG'} if output_sink is not None else {}
            if pnginfo is not None:
                # Crushed (quantized) tiles only; other tilesets keep optimize=True below.
                # Benchmark behind PNG_COMPRESS_LEVEL, see noise_crush.py: level 7 is 72.7 KB at 19 ms per 512x512
                # tile, against optimize=True 71.5 KB at 74 ms, and level 6 75.7 KB at 9 ms.
                imFinal.save(save_target, compress_level=PNG_COMPRESS_LEVEL, pnginfo=pnginfo, **save_format)
            else:
                imFinal.save(save_target, optimize=True, **save_format)
            if output_sink is not None:
                output_sink(save_target.getvalue())
        except FileExistsError:
            pass
        except (FileNotFoundError, OSError) as e:
            if e.errno == errno.ENOENT or isinstance(e, FileNotFoundError):
                output_dir = os.path.dirname(OutputFileFullPath)
                missing_paths = [output_dir] if output_dir else []
                raise as_missing_tileset_error(
                    OutputFileFullPath, missing_paths, e, for_output=True) from e
            raise

        del imComposite

        return
    finally:
        if should_cleanup_executor:
            executor.shutdown(wait=True)


if __name__ == '__main__':
    pass
