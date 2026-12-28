"""Tests for masked grid control-point spring relaxation."""

from __future__ import annotations

import unittest

import numpy as np
from hypothesis import given, settings as hyp_settings, strategies as st

import nornir_imageregistration
from nornir_imageregistration.grid_subdivision import (
    cell_unmasked_fractions,
    classify_fixed_grid_points,
)
from nornir_imageregistration.grid_layout_relax import (
    create_grid_spacing_layout,
    four_adjacent_indices,
    propagate_masked_grid_positions,
    set_local_similarity_rest_offsets,
)
from nornir_imageregistration.layout import Layout


class TestCellUnmaskedFractions(unittest.TestCase):
    @hyp_settings(max_examples=100, deadline=None)
    @given(
        height=st.integers(min_value=1, max_value=64),
        width=st.integers(min_value=1, max_value=64),
        cell_h=st.integers(min_value=1, max_value=32),
        cell_w=st.integers(min_value=1, max_value=32),
        center_y=st.floats(min_value=-32, max_value=96, allow_nan=False, allow_infinity=False),
        center_x=st.floats(min_value=-32, max_value=96, allow_nan=False, allow_infinity=False),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
    )
    def test_direct_counts_match_crop_image(
            self,
            height: int,
            width: int,
            cell_h: int,
            cell_w: int,
            center_y: float,
            center_x: float,
            seed: int,
    ) -> None:
        mask = np.random.default_rng(seed).random((height, width)) >= 0.5
        point = np.array([[center_y, center_x]], dtype=np.float64)
        actual = cell_unmasked_fractions(mask, point, (cell_h, cell_w))[0]
        origin = point[0] - (np.asarray((cell_h, cell_w), dtype=np.float64) / 2.0)
        cropped = nornir_imageregistration.CropImage(
            mask,
            int(origin[1]),
            int(origin[0]),
            cell_w,
            cell_h,
            cval=False,
        )
        assert cropped is not None
        expected = float(np.count_nonzero(cropped)) / float(cell_h * cell_w)
        self.assertEqual(actual, expected)

    def test_full_and_empty_cells(self) -> None:
        mask = np.zeros((64, 64), dtype=bool)
        mask[16:48, 16:48] = True
        points = np.array([
            [32.0, 32.0],  # fully inside tissue
            [0.0, 0.0],   # outside / empty
        ], dtype=np.float64)
        fractions = cell_unmasked_fractions(mask, points, cell_size=(16, 16))
        self.assertAlmostEqual(fractions[0], 1.0)
        self.assertAlmostEqual(fractions[1], 0.0)

    def test_partial_cell(self) -> None:
        mask = np.zeros((32, 32), dtype=bool)
        mask[:, :16] = True
        points = np.array([[16.0, 16.0]], dtype=np.float64)
        fractions = cell_unmasked_fractions(mask, points, cell_size=(16, 16))
        self.assertGreater(fractions[0], 0.4)
        self.assertLess(fractions[0], 0.6)

    def test_classify_requires_both_sides(self) -> None:
        source = np.array([[10.0, 10.0], [10.0, 30.0]], dtype=np.float64)
        target = source.copy()
        source_mask = np.ones((40, 40), dtype=bool)
        target_mask = np.ones((40, 40), dtype=bool)
        target_mask[:, 20:] = False
        fixed = classify_fixed_grid_points(
            source, target, cell_size=(8, 8), min_unmasked=0.25,
            source_mask=source_mask, target_mask=target_mask)
        self.assertTrue(fixed[0])
        self.assertFalse(fixed[1])

    def test_missing_mask_counts_as_unmasked(self) -> None:
        points = np.array([[5.0, 5.0]], dtype=np.float64)
        fixed = classify_fixed_grid_points(
            points, points, cell_size=(4, 4), min_unmasked=0.25,
            source_mask=None, target_mask=None)
        self.assertTrue(fixed[0])

    def test_cached_source_ok_skips_source_crop(self) -> None:
        from nornir_imageregistration.grid_subdivision import source_ok_for_grid_points

        source = np.array([[10.0, 10.0], [10.0, 30.0]], dtype=np.float64)
        target = source.copy()
        source_mask = np.ones((40, 40), dtype=bool)
        source_ok = source_ok_for_grid_points(source, (8, 8), 0.25, source_mask)
        # Target: first ok, second masked
        target_mask = np.ones((40, 40), dtype=bool)
        target_mask[:, 20:] = False
        fixed = classify_fixed_grid_points(
            source, target, cell_size=(8, 8), min_unmasked=0.25,
            source_mask=None,  # would be all-true without source_ok
            target_mask=target_mask,
            source_ok=source_ok)
        self.assertTrue(fixed[0])
        self.assertFalse(fixed[1])
        # source_ok alone can pin both if target is fully open
        fixed_open = classify_fixed_grid_points(
            source, target, cell_size=(8, 8), min_unmasked=0.25,
            source_ok=np.array([True, False]), target_mask=None)
        self.assertTrue(fixed_open[0])
        self.assertFalse(fixed_open[1])


class TestGridLayoutRelax(unittest.TestCase):
    def _identity_lattice(self, rows: int, cols: int, spacing: float = 10.0) -> np.ndarray:
        points = np.zeros((rows * cols, 2), dtype=np.float64)
        for r in range(rows):
            for c in range(cols):
                points[r * cols + c] = (r * spacing, c * spacing)
        return points

    def test_four_adjacent_corners(self) -> None:
        self.assertEqual(sorted(four_adjacent_indices(0, 3, 3)), [1, 3])
        self.assertEqual(sorted(four_adjacent_indices(4, 3, 3)), [1, 3, 5, 7])

    def test_fixed_nodes_do_not_move(self) -> None:
        rows, cols = 3, 3
        spacing = 10.0
        points = self._identity_lattice(rows, cols, spacing)
        fixed = np.ones(rows * cols, dtype=bool)
        fixed[4] = False  # center free
        # Move a fixed neighbor (seed index 1 = top-middle) rightward
        points[1, 1] += 5.0
        updated = propagate_masked_grid_positions(
            points, fixed, seed_indices=[1],
            grid_dims=(rows, cols), grid_spacing=(spacing, spacing))
        for i in range(rows * cols):
            if fixed[i]:
                np.testing.assert_allclose(updated[i], points[i])
        # Free center should have moved toward resolving tension with seed 1
        self.assertFalse(np.allclose(updated[4], points[4]))

    def test_chain_follows_moved_anchor_exactly(self) -> None:
        rows, cols = 1, 4
        spacing = 10.0
        points = self._identity_lattice(rows, cols, spacing)
        # indices 0 fixed, 1-3 free; move seed 0. No fixed-fixed pair, so the rests are the
        # grid spacing and equilibrium is the whole chain shifted with its anchor.
        fixed = np.array([True, False, False, False])
        points[0, 1] += 8.0
        updated = propagate_masked_grid_positions(
            points, fixed, seed_indices=[0],
            grid_dims=(rows, cols), grid_spacing=(spacing, spacing))
        expected = self._identity_lattice(rows, cols, spacing)
        expected[:, 1] += 8.0
        np.testing.assert_allclose(updated, expected, atol=1e-9)

    def test_solve_is_the_state_repeated_relax_sweeps_converge_to(self) -> None:
        """One call lands where Gauss-Seidel RelaxNode sweeps end, so a second call moves nothing."""
        rows, cols = 9, 9
        spacing = 10.0
        points = self._identity_lattice(rows, cols, spacing)
        fixed = np.zeros(rows * cols, dtype=bool)
        block = [r * cols + c for r in range(3, 6) for c in range(3, 6)]
        fixed[block] = True
        rng = np.random.default_rng(1)
        points[block] += rng.normal(scale=2.0, size=(len(block), 2))  # a warped fixed interior
        points[~fixed] += rng.normal(scale=3.0, size=(int((~fixed).sum()), 2))
        seeds = [int(i) for i in np.flatnonzero(fixed)]

        solved = propagate_masked_grid_positions(
            points, fixed, seed_indices=seeds, grid_dims=(rows, cols), grid_spacing=(spacing, spacing))

        # Independent route: the spring step itself, swept until nothing moves.
        layout = create_grid_spacing_layout(points, (rows, cols), (spacing, spacing))
        set_local_similarity_rest_offsets(layout, points, fixed, (rows, cols), (spacing, spacing))
        swept = points.copy()
        for _ in range(5000):
            moved = 0.0
            for i in np.flatnonzero(~fixed):
                moved = max(moved, float(np.linalg.norm(Layout.RelaxNode(layout, int(i), vector_scalar=1.0))))
                swept[i] = layout.nodes[int(i)].Position
            if moved < 1e-10:
                break
        np.testing.assert_allclose(solved, swept, atol=1e-6)

        again = propagate_masked_grid_positions(
            solved, fixed, seed_indices=seeds, grid_dims=(rows, cols), grid_spacing=(spacing, spacing))
        np.testing.assert_allclose(again, solved, atol=1e-9)

    def test_no_fixed_anchors_leaves_seed_unchanged(self) -> None:
        rows, cols = 2, 2
        spacing = 10.0
        points = self._identity_lattice(rows, cols, spacing)
        fixed = np.zeros(rows * cols, dtype=bool)
        original = points.copy()
        # Seed a free node; neighbors still relax once from that seed
        points[0, 1] += 5.0
        updated = propagate_masked_grid_positions(
            points, fixed, seed_indices=[0],
            grid_dims=(rows, cols), grid_spacing=(spacing, spacing))
        # Seed stays at its pre-wave position (seeds are not re-relaxed)
        np.testing.assert_allclose(updated[0], points[0])
        # Neighbors of the seed do move
        self.assertFalse(np.allclose(updated[1], original[1]))

    def test_cancel_before_the_solve_returns_the_input(self) -> None:
        rows, cols = 1, 12
        spacing = 10.0
        points = self._identity_lattice(rows, cols, spacing)
        fixed = np.zeros(rows * cols, dtype=bool)
        fixed[0] = True
        points[0, 1] += 5.0
        updated = propagate_masked_grid_positions(
            points, fixed, seed_indices=[0],
            grid_dims=(rows, cols), grid_spacing=(spacing, spacing),
            should_cancel=lambda: True)
        np.testing.assert_array_equal(updated, points)

    def test_all_fixed_returns_the_input(self) -> None:
        rows, cols = 2, 2
        points = self._identity_lattice(rows, cols)
        fixed = np.ones(rows * cols, dtype=bool)
        points[0, 0] += 3.0
        updated = propagate_masked_grid_positions(
            points, fixed, seed_indices=[0],
            grid_dims=(rows, cols), grid_spacing=(10.0, 10.0))
        np.testing.assert_allclose(updated, points)

    def test_rotated_rest_offsets_from_fixed_pairs(self) -> None:
        rows, cols = 3, 3
        spacing = 10.0
        # Identity lattice then rotate 90° about origin: (y,x) -> (x, -y)
        base = self._identity_lattice(rows, cols, spacing)
        angle = np.pi / 2.0
        rot = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ])
        # Apply rotation in (Y,X) as column vector
        points = (rot @ base.T).T
        fixed = np.ones(rows * cols, dtype=bool)
        # Leave rightmost column free
        for r in range(rows):
            fixed[r * cols + (cols - 1)] = False

        layout = create_grid_spacing_layout(points, (rows, cols), (spacing, spacing))
        set_local_similarity_rest_offsets(
            layout, points, fixed, (rows, cols), (spacing, spacing))

        # A free right-edge spring from col1->col2 should match a fixed right spring
        # from the same row (col0->col1), not axis-aligned spacing.
        i_fixed = 0 * cols + 0
        j_fixed = 0 * cols + 1
        expected = points[j_fixed] - points[i_fixed]
        i_free = 0 * cols + 1
        j_free = 0 * cols + 2
        got = layout.nodes[i_free].GetOffset(j_free)
        np.testing.assert_allclose(got, expected, atol=1e-6)
        # Must not be the axis-aligned fallback
        self.assertFalse(np.allclose(got, np.array([0.0, spacing])))

    @hyp_settings(deadline=None, max_examples=25)
    @given(angle_deg=st.floats(min_value=-45.0, max_value=45.0, allow_nan=False, allow_infinity=False))
    def test_rest_vector_magnitude_matches_spacing_under_rotation(self, angle_deg: float) -> None:
        rows, cols = 3, 3
        spacing = 12.0
        base = self._identity_lattice(rows, cols, spacing)
        angle = np.deg2rad(angle_deg)
        rot = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ])
        points = (rot @ base.T).T
        fixed = np.array([True, True, False,
                          True, True, False,
                          True, True, False], dtype=bool)
        layout = create_grid_spacing_layout(points, (rows, cols), (spacing, spacing))
        set_local_similarity_rest_offsets(
            layout, points, fixed, (rows, cols), (spacing, spacing))
        rest = layout.nodes[1].GetOffset(2)
        self.assertAlmostEqual(float(np.linalg.norm(rest)), spacing, places=5)

    @hyp_settings(deadline=None, max_examples=60)
    @given(
        rows=st.integers(min_value=1, max_value=12),
        cols=st.integers(min_value=1, max_value=12),
        fixed_fraction=st.floats(min_value=0.0, max_value=1.0),
        seed=st.integers(min_value=0, max_value=2 ** 31 - 1),
    )
    def test_rest_offsets_match_the_linear_scan(
            self, rows: int, cols: int, fixed_fraction: float, seed: int) -> None:
        """The KD-tree lookup picks the same sample, ties included, as the old linear scan."""
        rng = np.random.default_rng(seed)
        spacing = (10.0, 12.0)
        points = self._identity_lattice(rows, cols, 1.0) * np.array(spacing)
        points = points + rng.normal(scale=2.0, size=points.shape)
        fixed = rng.random(rows * cols) < fixed_fraction
        layout = create_grid_spacing_layout(points, (rows, cols), spacing)
        set_local_similarity_rest_offsets(layout, points, fixed, (rows, cols), spacing)
        expected = _linear_scan_rest_offsets(points, fixed, rows, cols, spacing)
        for (i, j), rest in expected.items():
            np.testing.assert_array_equal(layout.nodes[i].GetOffset(j), rest)


def _linear_scan_rest_offsets(
        points: np.ndarray, fixed: np.ndarray, rows: int, cols: int,
        spacing: tuple[float, float]) -> dict[tuple[int, int], np.ndarray]:
    """Reference: the O(edges × samples) nearest-sample scan the KD-tree replaced."""
    right: list[tuple[float, float, np.ndarray]] = []
    down: list[tuple[float, float, np.ndarray]] = []
    for row in range(rows):
        for col in range(cols):
            i = row * cols + col
            if col + 1 < cols and fixed[i] and fixed[i + 1]:
                right.append((row + 0.0, col + 0.5, points[i + 1] - points[i]))
            if row + 1 < rows and fixed[i] and fixed[i + cols]:
                down.append((row + 0.5, col + 0.0, points[i + cols] - points[i]))

    def nearest(samples, mid_r, mid_c, fallback):
        best, best_d2 = fallback, float('inf')
        for sr, sc, vec in samples:
            d2 = (sr - mid_r) ** 2 + (sc - mid_c) ** 2
            if d2 < best_d2:
                best_d2, best = d2, vec
        return best

    out: dict[tuple[int, int], np.ndarray] = {}
    for row in range(rows):
        for col in range(cols):
            i = row * cols + col
            if col + 1 < cols:
                j = i + 1
                out[(i, j)] = (points[j] - points[i] if fixed[i] and fixed[j] else
                               nearest(right, row + 0.0, col + 0.5, np.array([0.0, spacing[1]])))
            if row + 1 < rows:
                j = i + cols
                out[(i, j)] = (points[j] - points[i] if fixed[i] and fixed[j] else
                               nearest(down, row + 0.5, col + 0.0, np.array([spacing[0], 0.0])))
    return out


class TestLayoutRelaxNode(unittest.TestCase):
    def test_relax_node_and_fixed_ids(self) -> None:
        layout = Layout()
        layout.CreateNode(0, np.array([0.0, 0.0]))
        layout.CreateNode(1, np.array([0.0, 12.0]))
        layout.SetOffset(0, 1, offset=np.array([0.0, 10.0]), weight=1.0)
        before = layout.GetPosition(0).copy()
        Layout.RelaxNodes(layout, fixed_ids={0})
        np.testing.assert_allclose(layout.GetPosition(0), before)
        self.assertFalse(np.allclose(layout.GetPosition(1), [0.0, 12.0]))

        layout2 = Layout()
        layout2.CreateNode(0, np.array([0.0, 0.0]))
        layout2.CreateNode(1, np.array([0.0, 12.0]))
        layout2.SetOffset(0, 1, offset=np.array([0.0, 10.0]), weight=1.0)
        Layout.RelaxNode(layout2, 1)
        np.testing.assert_allclose(layout2.GetPosition(1), [0.0, 10.0])


if __name__ == '__main__':
    unittest.main()
