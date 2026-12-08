"""Tile transforms scaled for different source and target levels keep both scales.

TransformTile scales a tile's transform with ScaleWarped (tile images at another level than the
transform's source space) and ScaleFixed (output at another level). Both must apply to one copy:
a source point p at full resolution, at p * source_scale in the tile image, lands at
T(p) * target_scale in the output.
"""
from __future__ import annotations

import types
import unittest

import nornir_imageregistration.local_distortion_correction as ldc
import numpy as np
from nornir_imageregistration import assemble_tiles
from nornir_imageregistration.transforms.triangulation import Triangulation


def _warped_mesh() -> Triangulation:
    """A non-identity mesh: target = 1.1 * source + (30, -12), with one interior point displaced."""
    source = np.array([[0.0, 0.0], [0.0, 400.0], [400.0, 0.0], [400.0, 400.0], [200.0, 200.0]])
    target = source * 1.1 + np.array([30.0, -12.0])
    target[4] += np.array([7.0, -5.0])
    return Triangulation(np.hstack((target, source)))


_SOURCE_POINTS = np.array([[50.0, 60.0], [210.0, 190.0], [350.0, 120.0], [100.0, 330.0]])


class TestBothScales(unittest.TestCase):

    def _check(self, scaled, base: Triangulation, source_scale: float, target_scale: float) -> None:
        expected = np.asarray(base.Transform(_SOURCE_POINTS)) * target_scale
        actual = np.asarray(scaled.Transform(_SOURCE_POINTS * source_scale))
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_build_scaled_transform_applies_source_and_target_scale(self) -> None:
        for source_scale, target_scale in ((0.5, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 0.25), (0.5, 0.5)):
            with self.subTest(source_scale=source_scale, target_scale=target_scale):
                base = _warped_mesh()
                scaled = assemble_tiles._build_scaled_transform(base, source_scale, target_scale)
                self._check(scaled, base, source_scale, target_scale)

    def test_refine_warp_scaling_applies_source_and_target_scale(self) -> None:
        """local_distortion_correction scales its overlap warps the same way."""
        for source_scale, target_scale in ((0.5, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 0.25), (0.5, 0.5)):
            with self.subTest(source_scale=source_scale, target_scale=target_scale):
                base = _warped_mesh()
                tile = types.SimpleNamespace(Transform=base, image_to_source_space_scale=1.0 / source_scale)
                scaled, returned_source_scale = ldc._scale_tile_transform_for_warp(tile, target_scale)
                self.assertEqual(returned_source_scale, source_scale)
                self._check(scaled, base, source_scale, target_scale)

    def test_rigid_transforms_take_both_scales(self) -> None:
        """Translated mosaics hold RigidNoRotation tiles; ds64 output from ds16 tiles failed on ScaleWarped."""
        from nornir_imageregistration.transforms.rigid import Rigid, RigidNoRotation
        bases = (RigidNoRotation((30.0, -12.0)),
                 RigidNoRotation((30.0, -12.0), source_rotation_center=(200.0, 150.0)),
                 Rigid((30.0, -12.0), source_rotation_center=(200.0, 150.0), angle=0.1))
        for base in bases:
            for source_scale, target_scale in ((1 / 16, 1 / 64), (0.5, 0.25), (0.25, 0.5), (1.0, 0.25)):
                with self.subTest(base=type(base).__name__, source_scale=source_scale, target_scale=target_scale):
                    scaled = assemble_tiles._build_scaled_transform(base, source_scale, target_scale)
                    self._check(scaled, base, source_scale, target_scale)

    def test_base_transform_is_not_modified(self) -> None:
        base = _warped_mesh()
        before = base.points.copy()
        assemble_tiles._build_scaled_transform(base, 0.5, 0.25)
        np.testing.assert_array_equal(base.points, before)


if __name__ == '__main__':
    unittest.main()
