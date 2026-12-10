"""CuPy grid inverse must not cast its result to the query's integer dtype.

Assembly asks for the source coordinates of every output pixel with integer (int32) pixel
coordinates from ``GetROICoords``. ``GridTransform_GPUComponent.InverseTransform`` cast the
interpolated source coordinates to the query dtype, so on the GPU they were truncated to whole
pixels (mean shift about half a pixel down and right) and NaN (outside the grid) became
INT_MIN, a finite coordinate that passed ``InvalidIndices``. NumPy assembly kept float
coordinates. On RC2 0011 level 4 (130 Grid tiles) only 18% of the assembled codes matched between
the backends: mean |d| 3.8 codes, p99 20 (Raw8, 0-255), and 35k mask pixels differed. With float
coordinates the same CuPy assembly matches NumPy in 99.999% of pixels. Only tiles whose CuPy Delaunay
succeeded were affected; a degenerate triangulation fell back to SciPy and kept floats.
"""
from __future__ import annotations

import os
import tempfile
import unittest

import nornir_imageregistration
import numpy as np
import scipy.ndimage
from nornir_imageregistration import assemble, assemble_tiles, mosaic_tileset
from nornir_imageregistration.files.mosaicfile import MosaicFile

_TILE = 256
_GRID = 5  # control points per axis
_ORIGINS = ((0.0, 0.0), (_TILE * 0.8, 0.0), (0.0, _TILE * 0.8), (_TILE * 0.8, _TILE * 0.8))  # (x, y), 20% overlap


def _grid_transform_string(x0: float, y0: float, rng: np.random.Generator) -> str:
    """A grid transform for one tile: a regular lattice in the tile, jittered by a few pixels in the mosaic.

    The jitter makes the target points non-coplanar so the CuPy Delaunay builds the inverse (a regular lattice
    makes it fall back to SciPy, which never had the bug).
    """
    step = (_TILE - 1) / (_GRID - 1)
    values = []
    for iy in range(_GRID):
        for ix in range(_GRID):
            jx, jy = rng.uniform(-2.5, 2.5, 2)
            values += [x0 + ix * step + jx, y0 + iy * step + jy]
    vp = ' '.join(f'{v:.6f}' for v in values)
    return (f'GridTransform_double_2_2 vp {len(values)} {vp} '
            f'fp 7 0 {_GRID - 1} {_GRID - 1} 0 0 {_TILE - 1} {_TILE - 1}')


def _write_mosaic(folder: str) -> str:
    rng = np.random.default_rng(11)
    tile_dir = os.path.join(folder, '001')
    os.makedirs(tile_dir)
    mosaic = MosaicFile()
    for i, (x0, y0) in enumerate(_ORIGINS):
        # Smooth texture like EM: a sub-pixel shift changes the values, as it did on real tiles.
        texture = scipy.ndimage.gaussian_filter(rng.normal(0, 1, (_TILE, _TILE)), 1.5)
        texture = (texture - texture.min()) / (texture.max() - texture.min())
        name = f'{i:03d}.png'
        nornir_imageregistration.SaveImage(os.path.join(tile_dir, name), (texture * 250 + 2).astype(np.uint8),
                                           bpp=8)
        mosaic.ImageToTransformString[name] = _grid_transform_string(x0, y0, rng)
    path = os.path.join(folder, 't.mosaic')
    mosaic.Save(path)
    return path


@unittest.skipUnless(nornir_imageregistration.HasCudaDevice(), "needs a CUDA device")
class TestGridInverseIntegerQueryGpu(unittest.TestCase):

    def setUp(self) -> None:
        self._lib = nornir_imageregistration.GetActiveComputationLib()
        self._tmp = tempfile.TemporaryDirectory()
        self.mosaic_path = _write_mosaic(self._tmp.name)

    def tearDown(self) -> None:
        nornir_imageregistration.SetActiveComputationLib(self._lib)
        self._tmp.cleanup()

    def _assemble(self, lib: nornir_imageregistration.ComputationLib) -> tuple[np.ndarray, np.ndarray]:
        nornir_imageregistration.SetActiveComputationLib(lib)
        mosaic = nornir_imageregistration.Mosaic.LoadFromMosaicFile(self.mosaic_path)
        tileset = mosaic_tileset.CreateFromMosaic(mosaic, os.path.join(self._tmp.name, '001'),
                                                  image_to_source_space_scale=1, tile_value_scale=255)
        image, mask = assemble_tiles.TilesToImage(tileset, target_space_scale=1.0)
        return (nornir_imageregistration.EnsureNumpyArray(image).astype(np.float64),
                nornir_imageregistration.EnsureNumpyArray(mask).astype(bool))

    def test_integer_query_returns_float_source_coordinates(self) -> None:
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)
        transform = nornir_imageregistration.Mosaic.LoadFromMosaicFile(self.mosaic_path).ImageToTransform['000.png']
        # Includes points outside the grid (negative and past the tile), which must come back NaN.
        query = assemble.GetROICoords((-8, -8), (_TILE + 16, _TILE + 16))
        self.assertEqual(np.int32, query.dtype)
        got = nornir_imageregistration.EnsureNumpyArray(transform.InverseTransform(query, extrapolate=False))
        self.assertFalse(transform._discrete_transform._scipy_inverse_interp,
                         "the CuPy Delaunay must build this inverse, or the test does not cover it")
        self.assertEqual('f', got.dtype.kind)
        expected = nornir_imageregistration.EnsureNumpyArray(
            transform.InverseTransform(query.astype(np.float64), extrapolate=False))
        np.testing.assert_array_equal(np.isnan(expected), np.isnan(got))
        inside = ~np.isnan(expected).any(axis=1)
        self.assertGreater(int((~inside).sum()), 0)
        np.testing.assert_allclose(got[inside], expected[inside], atol=1e-6)

    def test_cupy_assembly_matches_numpy(self) -> None:
        np_image, np_mask = self._assemble(nornir_imageregistration.ComputationLib.numpy)
        cp_image, cp_mask = self._assemble(nornir_imageregistration.ComputationLib.cupy)
        self.assertEqual(np_image.shape, cp_image.shape)
        np.testing.assert_array_equal(np_mask, cp_mask)
        np_codes = np.rint(np_image * 255)[np_mask]
        cp_codes = np.rint(cp_image * 255)[np_mask]
        diff = np.abs(np_codes - cp_codes)
        # Measured with the fix: every code equal. Allow a rare one-code rounding step at x.5.
        self.assertLessEqual(float(diff.max()), 1.0)
        self.assertGreater(float((diff == 0).mean()), 0.999)


if __name__ == '__main__':
    unittest.main()
