"""Micro-benchmark for the control-point rectangle query (GetFixedPointsInRect, category 18).

Times GridTransform (a per-point Rectangle.contains loop until 2026-12-05, now the
vectorized helper on a float64 query) and a mesh (ControlPointBase's vectorized helper)
on grids of NORNIR_BENCH_POINTS control points, querying a rectangle that holds about a
quarter of them.
"""

from __future__ import annotations

import os

import numpy as np
import pyperf

import nornir_imageregistration as nir
from nornir_imageregistration.grid_subdivision import ITKGridDivision
from nornir_imageregistration.transforms import MeshWithRBFFallback
from nornir_imageregistration.transforms.gridtransform import GridTransform


def _section_grid(num_points: int) -> ITKGridDivision:
    """Rotated grid at mosaic magnitudes with about *num_points* control points."""
    spacing = 256
    side = int(np.ceil(np.sqrt(num_points)))
    transform = nir.transforms.Rigid(target_offset=(41234.5, 38765.25),
                                     source_rotation_center=(side * spacing / 2.0, side * spacing / 2.0),
                                     angle=0.05)
    return ITKGridDivision(source_shape=(side * spacing, side * spacing), cell_size=(spacing, spacing),
                           grid_spacing=(spacing, spacing), transform=transform)


def main() -> None:
    num_points = int(os.environ.get("NORNIR_BENCH_POINTS", "1000"))
    grid_transform = GridTransform(_section_grid(num_points))
    mesh = MeshWithRBFFallback(grid_transform.points.copy())
    target = grid_transform.TargetPoints
    lo = np.percentile(target, 25, axis=0)
    hi = np.percentile(target, 75, axis=0)
    bounds = nir.Rectangle.CreateFromBounds((lo[0], lo[1], hi[0], hi[1]))
    n = grid_transform.points.shape[0]

    runner = pyperf.Runner()
    runner.bench_func(f"grid_fixed_points_in_rect_{n}", grid_transform.GetFixedPointsInRect, bounds)
    runner.bench_func(f"mesh_fixed_points_in_rect_{n}", mesh.GetFixedPointsInRect, bounds)


if __name__ == "__main__":
    main()
