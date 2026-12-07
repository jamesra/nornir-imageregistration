"""Regression for #119 / #113: vectorized GetPointPairsInRect."""
from __future__ import annotations

import time
import unittest

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

import nornir_imageregistration as nir
from nornir_imageregistration.grid_subdivision import ITKGridDivision
from nornir_imageregistration.transforms import MeshWithRBFFallback
from nornir_imageregistration.transforms.controlpointbase import (
    _select_point_pairs_in_rect,
)
from nornir_imageregistration.transforms.gridtransform import (
    GridTransform,
    GridTransform_GPU,
    GridTransform_GPUComponent,
)


def _legacy_loop(point_pairs: np.ndarray, query_yx: np.ndarray, bounds) -> np.ndarray | None:
    output = None
    bounds_arr = nir.Rectangle.PrimitiveToRectangle(bounds).ToArray()
    for i in range(query_yx.shape[0]):
        y, x = query_yx[i, :]
        if nir.Rectangle.contains(bounds_arr, (y, x)):
            row = point_pairs[i, :]
            output = row if output is None else np.vstack((output, row))
    if output is not None and output.ndim == 1:
        output = np.reshape(output, (1, output.shape[0]))
    return output


def _rows_or_none(rows) -> np.ndarray | None:
    """Host copy of *rows*, with an empty selection reported as None."""
    if rows is None:
        return None
    host = np.asarray(rows.get() if hasattr(rows, 'get') else rows)
    return None if host.shape[0] == 0 else host


def _rotated_grid(target_offset: tuple[float, float]) -> ITKGridDivision:
    """Grid whose float32 control points have non-integer coordinates."""
    transform = nir.transforms.Rigid(target_offset=target_offset,
                                     source_rotation_center=(500.0, 500.0), angle=0.3)
    return ITKGridDivision(source_shape=(1000, 1000), cell_size=(200, 200),
                           grid_spacing=(90, 90), transform=transform)


# Offsets put the grid at small and at real mosaic magnitudes (float32 ulp up to ~0.004).
_GRID_OFFSETS = ((3.3, 7.7), (61234.5, 48765.25))

# Bound nudges: exact, below half a float32 ulp at every grid magnitude (where a float32
# comparison would round the bound onto the control point), and larger than an ulp.
_NUDGES = st.sampled_from([0.0, 1e-9, -1e-9, 1e-6, -1e-6, 0.01, -0.01, 0.5, -0.5])


class TestGridPointPairsInRect(unittest.TestCase):
    """Grid transforms select the same rows as the legacy inclusive Rectangle.contains loop."""

    grids: list[ITKGridDivision]

    @classmethod
    def setUpClass(cls) -> None:
        cls.grids = [_rotated_grid(offset) for offset in _GRID_OFFSETS]

    def _check_matches_legacy(self, transform, grid_index: int, corners: tuple[int, int],
                              nudges: tuple[float, float, float, float], use_source: bool) -> None:
        pairs = np.asarray(nir.EnsureNumpyArray(transform.points))
        query = pairs[:, 2:4] if use_source else pairs[:, 0:2]
        a = query[corners[0] % query.shape[0]].astype(np.float64)
        b = query[corners[1] % query.shape[0]].astype(np.float64)
        bounds = nir.Rectangle.CreateFromBounds((min(a[0], b[0]) + nudges[0], min(a[1], b[1]) + nudges[1],
                                                 max(a[0], b[0]) + nudges[2], max(a[1], b[1]) + nudges[3]))
        expected = _legacy_loop(pairs, query, bounds)
        got = transform.GetWarpedPointsInRect(bounds) if use_source else transform.GetFixedPointsInRect(bounds)
        got_host = _rows_or_none(got)
        if expected is None:
            self.assertIsNone(got_host, f'grid {grid_index} bounds {bounds}')
        else:
            self.assertIsNotNone(got_host, f'grid {grid_index} bounds {bounds}')
            np.testing.assert_array_equal(got_host, expected)

    @settings(deadline=None, max_examples=150)
    @given(grid_index=st.integers(0, len(_GRID_OFFSETS) - 1),
           corners=st.tuples(st.integers(0, 10_000), st.integers(0, 10_000)),
           nudges=st.tuples(_NUDGES, _NUDGES, _NUDGES, _NUDGES),
           use_source=st.booleans())
    def test_host_grid_matches_legacy_loop(self, grid_index, corners, nudges, use_source):
        transform = GridTransform(self.grids[grid_index])
        self._check_matches_legacy(transform, grid_index, corners, nudges, use_source)

    @unittest.skipUnless(nir.HasCudaDevice(), 'needs a CUDA device')
    @settings(deadline=None, max_examples=40)
    @given(grid_index=st.integers(0, len(_GRID_OFFSETS) - 1),
           corners=st.tuples(st.integers(0, 10_000), st.integers(0, 10_000)),
           nudges=st.tuples(_NUDGES, _NUDGES, _NUDGES, _NUDGES),
           use_source=st.booleans(),
           gpu_class=st.sampled_from([GridTransform_GPUComponent, GridTransform_GPU]))
    def test_gpu_grid_matches_legacy_loop(self, grid_index, corners, nudges, use_source, gpu_class):
        import cupy as cp

        transform = gpu_class(self.grids[grid_index])
        self.assertIs(cp.get_array_module(transform.points), cp)
        self._check_matches_legacy(transform, grid_index, corners, nudges, use_source)

    def test_single_hit_is_one_row(self):
        transform = GridTransform(self.grids[0])
        y, x = (float(v) for v in transform.TargetPoints[5])
        got = transform.GetFixedPointsInRect(nir.Rectangle.CreateFromBounds((y, x, y, x)))
        assert got is not None
        np.testing.assert_array_equal(got, transform.points[5:6, :])

    def test_all_hit_returns_every_row(self):
        transform = GridTransform(self.grids[1])
        got = transform.GetFixedPointsInRect(nir.Rectangle.CreateFromBounds((-1e7, -1e7, 1e7, 1e7)))
        np.testing.assert_array_equal(got, transform.points)


class TestSelectPointPairsInRect(unittest.TestCase):

    def test_matches_legacy_loop(self):
        rng = np.random.default_rng(0)
        pairs = rng.random((200, 4)) * 100.0
        bounds = nir.Rectangle.CreateFromBounds((20.0, 20.0, 80.0, 80.0))
        legacy = _legacy_loop(pairs, pairs[:, 0:2], bounds)
        vectorized = _select_point_pairs_in_rect(pairs, pairs[:, 0:2], bounds)
        self.assertIsNotNone(legacy)
        self.assertIsNotNone(vectorized)
        np.testing.assert_allclose(vectorized, legacy)

    def test_empty_rect_returns_none(self):
        pairs = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
        bounds = nir.Rectangle.CreateFromBounds((50.0, 50.0, 60.0, 60.0))
        self.assertIsNone(_select_point_pairs_in_rect(pairs, pairs[:, 0:2], bounds))

    def test_mesh_get_fixed_points_in_rect(self):
        pairs = np.array(
            [[0.0, 0.0, 0.0, 0.0],
             [10.0, 10.0, 10.0, 10.0],
             [5.0, 5.0, 5.0, 5.0],
             [100.0, 100.0, 100.0, 100.0]],
            dtype=np.float64,
        )
        mesh = MeshWithRBFFallback(pairs)
        bounds = nir.Rectangle.CreateFromBounds((0.0, 0.0, 20.0, 20.0))
        got = mesh.GetFixedPointsInRect(bounds)
        self.assertEqual(got.shape[0], 3)

    def test_vectorized_faster_than_legacy_loop(self):
        rng = np.random.default_rng(1)
        n = 4000
        pairs = rng.random((n, 4)) * 100.0
        bounds = nir.Rectangle.CreateFromBounds((25.0, 25.0, 75.0, 75.0))
        t0 = time.perf_counter()
        for _ in range(3):
            _legacy_loop(pairs, pairs[:, 0:2], bounds)
        legacy_ms = (time.perf_counter() - t0) / 3 * 1000
        t0 = time.perf_counter()
        for _ in range(30):
            _select_point_pairs_in_rect(pairs, pairs[:, 0:2], bounds)
        vec_ms = (time.perf_counter() - t0) / 30 * 1000
        self.assertLess(vec_ms * 20, legacy_ms, msg=f'legacy={legacy_ms:.2f}ms vec={vec_ms:.2f}ms')

    @unittest.skipUnless(nir.HasCudaDevice(), 'needs a CUDA device')
    def test_cupy_pairs_stay_on_device(self):
        import cupy as cp

        pairs = cp.asarray(
            [[0.0, 0.0, 0.0, 0.0],
             [10.0, 10.0, 10.0, 10.0],
             [100.0, 100.0, 100.0, 100.0]],
            dtype=cp.float64,
        )
        bounds = nir.Rectangle.CreateFromBounds((0.0, 0.0, 20.0, 20.0))
        got = _select_point_pairs_in_rect(pairs, pairs[:, 0:2], bounds)
        self.assertIsNotNone(got)
        self.assertIs(cp.get_array_module(got), cp)
        self.assertEqual(int(got.shape[0]), 2)


if __name__ == '__main__':
    unittest.main()
