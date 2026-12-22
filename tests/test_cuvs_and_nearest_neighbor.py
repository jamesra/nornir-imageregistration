"""Tests for HasCuVS() and the nearest-neighbor index abstraction (scipy/CuVS)."""
import unittest
import numpy as np
import nornir_imageregistration
from nornir_imageregistration.nearest_neighbor import (
    CUVS_NN_MIN_POINTS_DEFAULT,
    _CuVSNNIndex,
    _ScipyNNIndex,
    _ensure_cupy_float32,
    build_nearest_neighbor_index,
)
from nornir_imageregistration.spatial_distance import cdist as pairwise_cdist
from parity_tolerances import PARITY_ATOL_FLOAT32, PARITY_ATOL_LOOSE, PARITY_ATOL_LOOSEST, PARITY_RTOL_LOOSE


def _to_numpy(x):
    """Convert array to numpy for assertions (handles CuPy)."""
    return np.asarray(x) if not hasattr(x, "get") else x.get()


class TestHasCuVS(unittest.TestCase):
    """HasCuVS() is detected and cached at startup; no import error when CuVS is missing."""

    def test_has_cuvs_returns_bool(self):
        self.assertIsInstance(nornir_imageregistration.HasCuVS(), bool)

    def test_has_cuvs_false_when_cupy_missing(self):
        # When CuPy is not available, HasCuVS must be False. When CuPy is available
        # but CuVS is not (e.g. Windows), HasCuVS is also False.
        if not nornir_imageregistration.HasCupy():
            self.assertFalse(nornir_imageregistration.HasCuVS())


class TestCdistDtypePromotion(unittest.TestCase):
    """Mixed-dtype cdist inputs are promoted, never downcast, so the query's dtype can't set the precision."""

    def test_mixed_dtypes_promote_to_common_type(self):
        from nornir_imageregistration.spatial_distance import _cdist_same_dtype
        control = np.zeros((3, 2), dtype=np.float32)
        for query_dtype, expected in ((np.float64, np.float64), (np.int32, np.float64), (np.float32, np.float32)):
            with self.subTest(query=np.dtype(query_dtype).name):
                xa, xb = _cdist_same_dtype(np.zeros((2, 2), dtype=query_dtype), control, np)
                self.assertEqual(np.dtype(expected), xa.dtype)
                self.assertEqual(np.dtype(expected), xb.dtype)


class TestNearestNeighborIndex(unittest.TestCase):
    """build_nearest_neighbor_index and .query(points, k=1) match cKDTree-style behavior."""

    def test_build_and_query_single_point(self):
        pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        idx = build_nearest_neighbor_index(pts)
        d, i = idx.query(pts[:1], k=1)
        self.assertEqual(d, 0.0)
        self.assertEqual(i, 0)

    def test_build_and_query_batch(self):
        pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        idx = build_nearest_neighbor_index(pts)
        d, i = idx.query(pts, k=1)
        np.testing.assert_array_almost_equal(_to_numpy(d), [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(_to_numpy(i), [0, 1, 2])

    def test_query_nearest_other_point(self):
        pts = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        idx = build_nearest_neighbor_index(pts)
        # query [1.5, 0] -> unique nearest is index 1 (distance 0.5)
        d, i = idx.query(np.array([[1.5, 0.0]], dtype=np.float32), k=1)
        self.assertEqual(int(_to_numpy(i)), 1)
        self.assertAlmostEqual(float(_to_numpy(d)), 0.5)

    def test_below_gate_uses_scipy_ckdtree(self):
        rng = np.random.RandomState(0)
        pts = rng.randn(256, 2).astype(np.float32)
        idx = build_nearest_neighbor_index(pts)
        self.assertIsInstance(idx, _ScipyNNIndex)

    def test_at_gate_uses_cuvs_when_available(self):
        rng = np.random.RandomState(0)
        pts = rng.randn(CUVS_NN_MIN_POINTS_DEFAULT, 2).astype(np.float32)
        idx = build_nearest_neighbor_index(pts)
        if nornir_imageregistration.UsingCupy() and nornir_imageregistration.HasCuVS():
            self.assertIsInstance(idx, _CuVSNNIndex)
            d, i = idx.query(pts[:1], k=1)
            self.assertEqual(int(_to_numpy(i)), 0)
            self.assertAlmostEqual(float(_to_numpy(d)), 0.0, places=5)
        else:
            self.assertIsInstance(idx, _ScipyNNIndex)


class TestGpuCdistUsesCuVS(unittest.TestCase):
    """GPU pairwise cdist stays on device when CuVS is available (no size gate)."""

    @unittest.skipUnless(
        nornir_imageregistration.HasCudaDevice() and nornir_imageregistration.HasCuVS(),
        "needs a CUDA device and CuVS",
    )
    def test_cupy_cdist_stays_on_device(self):
        import cupy as cp

        rng = np.random.RandomState(0)
        host = rng.randn(32, 2).astype(np.float32)
        xa = cp.asarray(host)
        dist = pairwise_cdist(xa, xa)
        self.assertIs(cp.get_array_module(dist), cp)
        np.testing.assert_allclose(
            _to_numpy(dist.diagonal()),
            np.zeros(host.shape[0]),
            atol=PARITY_ATOL_FLOAT32,
        )

    @unittest.skipUnless(
        nornir_imageregistration.HasCudaDevice() and nornir_imageregistration.HasCuVS(),
        "needs a CUDA device and CuVS",
    )
    def test_cupy_cdist_mixed_float32_float64(self):
        import cupy as cp

        xa = cp.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=cp.float32)
        xb = cp.asarray([[0.0, 0.0], [0.0, 1.0]], dtype=cp.float64)
        dist = pairwise_cdist(xa, xb)
        self.assertIs(cp.get_array_module(dist), cp)
        np.testing.assert_allclose(_to_numpy(dist[0, 0]), 0.0, atol=PARITY_ATOL_FLOAT32)
        np.testing.assert_allclose(_to_numpy(dist[1, 1]), np.sqrt(2.0), atol=PARITY_ATOL_FLOAT32)

    @unittest.skipUnless(
        nornir_imageregistration.HasCudaDevice() and nornir_imageregistration.HasCuVS(),
        "needs a CUDA device and CuVS",
    )
    def test_cupy_cdist_strided_view_matches_contiguous(self):
        """CuVS must not interpret (N,4)[:, 2:4] SourcePoint views as packed rows."""
        import cupy as cp

        rng = np.random.RandomState(0)
        packed = rng.randn(64, 4).astype(np.float32)
        packed[:, 0:2] = packed[:, 0:2] * 100.0
        packed[:, 2:4] = packed[:, 2:4] * 200.0
        gpu_packed = cp.asarray(packed)
        strided = gpu_packed[:, 2:4]
        self.assertFalse(bool(strided.flags.c_contiguous))
        dist_view = pairwise_cdist(strided, strided)
        dist_contig = pairwise_cdist(cp.ascontiguousarray(strided), cp.ascontiguousarray(strided))
        np.testing.assert_allclose(
            _to_numpy(dist_view),
            _to_numpy(dist_contig),
            atol=PARITY_ATOL_LOOSEST,
            rtol=PARITY_RTOL_LOOSE,
        )
        self.assertLess(float(_to_numpy(dist_view).max()), 1.0e6)


class TestEnsureCupyFloat32Contiguity(unittest.TestCase):
    """`_ensure_cupy_float32` must pack strided control-point views for CuVS."""

    @unittest.skipUnless(nornir_imageregistration.HasCudaDevice(), "needs a CUDA device")
    def test_strided_float32_view_is_packed(self):
        """`cp.asarray` is a no-op on a float32 view, so strides must be fixed here."""
        import cupy as cp

        rng = np.random.RandomState(0)
        packed = rng.randn(64, 4).astype(np.float32)
        strided = cp.asarray(packed)[:, 2:4]
        self.assertFalse(bool(strided.flags.c_contiguous))

        out = _ensure_cupy_float32(strided)
        self.assertTrue(bool(out.flags.c_contiguous))
        np.testing.assert_array_equal(_to_numpy(out), packed[:, 2:4])

    @unittest.skipUnless(nornir_imageregistration.HasCudaDevice(), "needs a CUDA device")
    def test_host_and_contiguous_inputs_still_packed(self):
        import cupy as cp

        rng = np.random.RandomState(1)
        host = rng.randn(8, 2).astype(np.float64)
        for candidate in (host, cp.asarray(host, dtype=cp.float32)):
            out = _ensure_cupy_float32(candidate)
            self.assertIs(cp.get_array_module(out), cp)
            self.assertEqual(out.dtype, cp.float32)
            self.assertTrue(bool(out.flags.c_contiguous))
            np.testing.assert_allclose(_to_numpy(out), host.astype(np.float32))

    @unittest.skipUnless(nornir_imageregistration.HasCudaDevice(), "needs a CUDA device")
    def test_single_point_vector_becomes_row(self):
        out = _ensure_cupy_float32(np.asarray([3.0, 4.0], dtype=np.float64))
        self.assertEqual(out.shape, (1, 2))
        self.assertTrue(bool(out.flags.c_contiguous))

    @unittest.skipUnless(
        nornir_imageregistration.HasCudaDevice() and nornir_imageregistration.HasCuVS(),
        "needs a CUDA device and CuVS",
    )
    def test_strided_view_query_matches_contiguous_above_gate(self):
        """End-to-end: above the gate a (N,4)[:, 2:4] view must not read packed garbage."""
        import cupy as cp

        rng = np.random.RandomState(2)
        n = CUVS_NN_MIN_POINTS_DEFAULT
        packed = rng.randn(n, 4).astype(np.float32)
        packed[:, 0:2] *= 100.0
        strided = cp.asarray(packed)[:, 2:4]
        self.assertFalse(bool(strided.flags.c_contiguous))

        idx_view = build_nearest_neighbor_index(strided)
        idx_contig = build_nearest_neighbor_index(cp.ascontiguousarray(strided))
        self.assertIsInstance(idx_view, _CuVSNNIndex)

        probe = strided[:16]
        d_view, i_view = idx_view.query(probe, k=1)
        d_contig, i_contig = idx_contig.query(cp.ascontiguousarray(probe), k=1)
        np.testing.assert_array_equal(_to_numpy(i_view), _to_numpy(i_contig))
        np.testing.assert_allclose(_to_numpy(d_view), _to_numpy(d_contig), atol=PARITY_ATOL_LOOSE)
        np.testing.assert_allclose(_to_numpy(d_view), np.zeros(16), atol=PARITY_ATOL_LOOSE)


class TestLateCupyCuVSImport(unittest.TestCase):
    """#118: CuVS bind must succeed after CuPy is selected post-import."""

    def test_get_cuvs_retries_after_cupy_becomes_active(self):
        from unittest.mock import MagicMock, patch

        import nornir_imageregistration.nearest_neighbor as nn

        saved_bf = nn._cuvs_brute_force
        saved_failed = nn._cuvs_import_failed
        self.addCleanup(setattr, nn, '_cuvs_brute_force', saved_bf)
        self.addCleanup(setattr, nn, '_cuvs_import_failed', saved_failed)

        nn._cuvs_brute_force = None
        nn._cuvs_import_failed = False

        with patch.object(nn, 'UsingCupy', return_value=False), \
                patch.object(nn, 'HasCuVS', return_value=True):
            self.assertIsNone(nn._get_cuvs_brute_force())
            self.assertIsNone(nn._cuvs_brute_force)
            self.assertFalse(nn._cuvs_import_failed)

        mock_bf = MagicMock(name='brute_force')
        mock_neighbors = MagicMock()
        mock_neighbors.brute_force = mock_bf
        with patch.object(nn, 'UsingCupy', return_value=True), \
                patch.object(nn, 'HasCuVS', return_value=True), \
                patch.dict('sys.modules', {
                    'cuvs': MagicMock(),
                    'cuvs.neighbors': mock_neighbors,
                }):
            got = nn._get_cuvs_brute_force()

        self.assertIs(got, mock_bf)
        self.assertIs(nn._cuvs_brute_force, mock_bf)


if __name__ == "__main__":
    unittest.main()
