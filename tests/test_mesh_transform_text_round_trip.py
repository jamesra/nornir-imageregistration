"""Saving and loading a mesh transform must not move its points.

The writer normalized the mapped points by (right - left) but recorded an extent of (right - left) + 1, so every
save stretched them by up to one pixel and repeated saves added up (RC2 148-147, 2026-12-24).
"""

from __future__ import annotations

import unittest

import numpy as np

import nornir_imageregistration
from nornir_imageregistration.transforms.factory import (
    LoadTransform,
    _MeshTransformToIRToolsString,
)
from nornir_imageregistration.transforms.meshwithrbffallback import MeshWithRBFFallback

FULL_RESOLUTION_PX = 120_377.53  # Extents this large need more digits than the text keeps.
SAVES = 5
# GPU transforms hold float32: each save may round once at the largest coordinate.
TOLERANCE_PX = SAVES * float(np.spacing(np.float32(FULL_RESOLUTION_PX)))


class TestMeshTransformTextRoundTrip(unittest.TestCase):

    def _points(self, extent: float) -> np.ndarray:
        rng = np.random.default_rng(148147)
        return np.hstack((rng.uniform(0, extent, (40, 2)), rng.uniform(0.1 * extent, extent, (40, 2))))

    def test_repeated_saves_leave_the_points_in_place(self) -> None:
        for extent in (8_000.0, FULL_RESOLUTION_PX):
            with self.subTest(extent=extent):
                points = self._points(extent)
                transform = MeshWithRBFFallback(points)
                for _ in range(SAVES):
                    transform = LoadTransform(_MeshTransformToIRToolsString(transform))
                loaded = nornir_imageregistration.EnsureNumpyArray(transform.points)
                np.testing.assert_allclose(loaded, points, rtol=0, atol=TOLERANCE_PX)


if __name__ == '__main__':
    unittest.main()
