"""The GPU piecewise-linear interpolator uses SciPy's Qhull triangulation and matches SciPy's results.

CuPy grid and mesh transforms built their interpolators with cupyx's own Delaunay, which triangulated
differently from the Qhull triangulation NumPy runs use and cost about 18 ms per 64-point tile grid in
kernel launches. ``_HostDelaunayDeviceLinearND`` triangulates with Qhull on the host and evaluates on the
GPU with SciPy's arithmetic, so NaN (outside the hull) matches exactly and values match bit for bit except
for points on an edge two triangles share.
"""
from __future__ import annotations

import unittest

import nornir_imageregistration
import numpy as np
import scipy.interpolate
import scipy.spatial
from nornir_imageregistration.transforms import gridtransform


def _cases() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(0)
    yy, xx = np.meshgrid(np.linspace(0, 1023, 9), np.linspace(0, 1023, 9), indexing='ij')
    lattice = np.stack([yy.ravel(), xx.ravel()], 1)
    random_points = rng.uniform(0, 1000, (300, 2))
    return {
        # Cocircular quads: Qhull picks a diagonal; the device must use the same one.
        'regular lattice': (lattice, lattice * 0.97 + 3.0),
        # Jittered lattice far from the origin, as a section's tile grid in mosaic space.
        'jittered lattice at 60000 px': (lattice + rng.normal(0, 3, lattice.shape) + 60000.0, lattice),
        'random mesh': (random_points, random_points @ np.array([[1.01, 0.02], [-0.03, 0.98]]) + 5.0),
    }


@unittest.skipUnless(nornir_imageregistration.HasCudaDevice(), "needs a CUDA device")
class TestHostDelaunayDeviceLinearND(unittest.TestCase):

    def test_matches_scipy(self) -> None:
        import cupy as cp
        for name, (target, source) in _cases().items():
            with self.subTest(case=name):
                lo = np.floor(target.min(axis=0)) - 10
                hi = target.max(axis=0) + 10
                qy, qx = np.meshgrid(np.arange(lo[0], hi[0], 1.5), np.arange(lo[1], hi[1], 1.5), indexing='ij')
                query = np.vstack([np.stack([qy.ravel(), qx.ravel()], 1), target])  # includes every vertex
                tri = scipy.spatial.Delaunay(target)
                expected = scipy.interpolate.LinearNDInterpolator(tri, source)(query)
                got = cp.asnumpy(gridtransform._HostDelaunayDeviceLinearND(tri, source)(cp.asarray(query)))
                self.assertEqual(np.float64, got.dtype)
                np.testing.assert_array_equal(np.isnan(expected), np.isnan(got))
                inside = ~np.isnan(expected).any(axis=1)
                self.assertGreater(int((~inside).sum()), 0)
                np.testing.assert_allclose(got[inside], expected[inside], rtol=0, atol=1e-9)
                # Bit-identical except on shared edges.
                self.assertGreater(float((got[inside] == expected[inside]).all(axis=1).mean()), 0.999)

    def test_host_query_returns_host_array(self) -> None:
        target, source = _cases()['random mesh']
        interp = gridtransform._HostDelaunayDeviceLinearND(scipy.spatial.Delaunay(target), source)
        got = interp(target[:5])
        self.assertIsInstance(got, np.ndarray)
        np.testing.assert_allclose(got, source[:5], atol=1e-9)

    def test_builder_uses_qhull_on_cupy(self) -> None:
        previous = nornir_imageregistration.GetActiveComputationLib()
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)
        try:
            target, source = _cases()['regular lattice']
            interp, on_host = gridtransform._build_linear_nd_interpolator(target, source)
        finally:
            nornir_imageregistration.SetActiveComputationLib(previous)
        self.assertFalse(on_host)
        self.assertIsInstance(interp, gridtransform._HostDelaunayDeviceLinearND)
        np.testing.assert_array_equal(scipy.spatial.Delaunay(target).simplices, interp.tri.simplices)


if __name__ == '__main__':
    unittest.main()
