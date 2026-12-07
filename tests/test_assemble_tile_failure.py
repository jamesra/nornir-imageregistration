"""A tile that cannot be read must fail the assembly, not leave a hole in a returned image.

Docs RC, prod-1.7.36, section 697: three of four tiles failed to load with ``[Errno 12] Cannot allocate
memory``, were logged as "Tile does not exist", and the image with one tile was saved and recorded as current.
"""

from __future__ import annotations

import errno
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import nornir_imageregistration
import nornir_imageregistration.core._core as core
from nornir_imageregistration import assemble_tiles
from nornir_imageregistration.exceptions import AssembleTileError
from nornir_imageregistration.transforms.rigid import Rigid


def _build_row(tmp_dir: str, n_tiles: int = 4, tile_shape: tuple[int, int] = (64, 64)):
    """Write ``n_tiles`` overlapping tiles in a row and return their tileset."""
    transforms = []
    image_paths = []
    stride = float(tile_shape[1]) * 0.75
    for i in range(n_tiles):
        img = np.full(tile_shape, fill_value=float(i + 1) / n_tiles, dtype=np.float32)
        png_path = os.path.join(tmp_dir, f'{i:03d}.png')
        nornir_imageregistration.SaveImage(png_path, img, bpp=8)
        image_paths.append(png_path)
        transforms.append(Rigid(target_offset=(0.0, i * stride)))
    tileset = nornir_imageregistration.mosaic_tileset.Create(transforms, image_paths, image_to_source_space_scale=1.0)
    # Read every tile's size now, as production had before the pixel reads failed: only the load fails.
    _ = tileset.TargetBoundingBox
    for tile in tileset.values():
        _ = tile.ImageSize, tile.TargetSpaceBoundingBox
    return tileset


def _corrupt(path: str) -> None:
    """Replace a tile with bytes that are not an image, so loading it fails in any process."""
    with open(path, 'wb') as f:
        f.write(b'not an image')


class TestAssembleTileFailure(unittest.TestCase):
    """Every assemble path raises AssembleTileError naming the tiles that failed."""

    def setUp(self) -> None:
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)

    def _assert_fails_naming_tiles(self, assemble) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tileset = _build_row(tmp_dir)
            bad = [os.path.join(tmp_dir, '001.png'), os.path.join(tmp_dir, '003.png')]
            for path in bad:
                _corrupt(path)
            with self.assertRaises(AssembleTileError) as ctx:
                assemble(tileset)
            self.assertEqual(sorted(ctx.exception.failed_tiles), sorted(bad))
            for path in bad:
                self.assertIn(path, str(ctx.exception))

    def test_serial(self) -> None:
        self._assert_fails_naming_tiles(assemble_tiles.TilesToImage)

    def test_threaded(self) -> None:
        self._assert_fails_naming_tiles(assemble_tiles.TilesToImageThreaded)

    def test_parallel(self) -> None:
        self._assert_fails_naming_tiles(assemble_tiles.TilesToImageParallel)

    def test_assemble_image(self) -> None:
        """The entry point buildmanager uses (Parallel on NumPy with more than one tile)."""
        self._assert_fails_naming_tiles(lambda tileset: tileset.AssembleImage())

    def _assert_first_tile_failure_is_listed(self, assemble, damage) -> None:
        """Docs RC, prod-1.7.38: an unreadable first tile crashed _assemble_output_dtype with a bare OSError."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tileset = _build_row(tmp_dir)
            bad = [os.path.join(tmp_dir, '000.png'), os.path.join(tmp_dir, '002.png')]
            for path in bad:
                damage(path)
            with self.assertRaises(AssembleTileError) as ctx:
                assemble(tileset)
            self.assertEqual(sorted(ctx.exception.failed_tiles), sorted(bad))

    def test_first_tile_truncated(self) -> None:
        def truncate(path: str) -> None:
            with open(path, 'rb') as f:
                data = f.read()
            with open(path, 'wb') as f:
                f.write(data[:len(data) // 2])

        for assemble in (assemble_tiles.TilesToImage, assemble_tiles.TilesToImageThreaded,
                         assemble_tiles.TilesToImageParallel):
            with self.subTest(assemble=assemble.__name__):
                self._assert_first_tile_failure_is_listed(assemble, truncate)

    def test_first_tile_missing(self) -> None:
        for assemble in (assemble_tiles.TilesToImage, assemble_tiles.TilesToImageThreaded,
                         assemble_tiles.TilesToImageParallel):
            with self.subTest(assemble=assemble.__name__):
                self._assert_first_tile_failure_is_listed(assemble, os.remove)

    def test_no_tile_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tileset = _build_row(tmp_dir)
            for tile in tileset.values():
                _corrupt(tile.ImagePath)
            with self.assertRaises(AssembleTileError) as ctx:
                assemble_tiles.TilesToImage(tileset)
            self.assertEqual(sorted(ctx.exception.failed_tiles), sorted(t.ImagePath for t in tileset.values()))

    def test_folder_in_place_of_a_tile_is_reported_as_a_directory(self) -> None:
        """Docs RC, prod-1.7.38: a folder in a tile's place was reported as "Unable to load image"."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tileset = _build_row(tmp_dir)
            folder = os.path.join(tmp_dir, '001.png')
            os.remove(folder)
            os.mkdir(folder)
            with self.assertRaises(IsADirectoryError):
                nornir_imageregistration.LoadImage(folder)
            with self.assertRaises(AssembleTileError) as ctx:
                assemble_tiles.TilesToImage(tileset)
            self.assertEqual(ctx.exception.failed_tiles, [folder])
            self.assertIn('Is a directory', str(ctx.exception))
            self.assertNotIn('Unable to load image', str(ctx.exception))

    def test_read_error_is_reported_as_it_happened(self) -> None:
        """An existing tile whose read fails is not reported as missing; the OS error is kept."""
        real_load = core._load_image_by_extension_once

        def load(path, *args, **kwargs):
            if path.endswith('002.png'):
                raise OSError(errno.ENOMEM, 'Cannot allocate memory')
            return real_load(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tileset = _build_row(tmp_dir)
            with mock.patch.object(core, '_load_image_by_extension_once', load), \
                    self.assertRaises(AssembleTileError) as ctx:
                assemble_tiles.TilesToImage(tileset)
        message = str(ctx.exception)
        self.assertIn('Cannot allocate memory', message)
        self.assertNotIn('does not exist', message)

    def test_complete_assembly_unchanged(self) -> None:
        """With every tile readable the paths still agree and nothing is raised."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tileset = _build_row(tmp_dir)
            serial, serial_mask = assemble_tiles.TilesToImage(tileset)
            parallel, parallel_mask = assemble_tiles.TilesToImageParallel(tileset)
        np.testing.assert_array_equal(serial_mask, parallel_mask)
        np.testing.assert_array_equal(serial, parallel)


if __name__ == '__main__':
    unittest.main()
