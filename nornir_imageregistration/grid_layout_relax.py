"""Spring-layout relaxation for masked grid control points.

Builds a 4-neighbor mosaic :class:`~nornir_imageregistration.layout.Layout` over
grid TargetPoints, pins well-masked nodes, and settles the masked (free) nodes
connected to a moved seed at spring equilibrium.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from nornir_imageregistration.igrid import IGrid
from nornir_imageregistration.layout import Layout
from nornir_imageregistration.grid_subdivision import (
    classify_fixed_grid_points,
)

def _index_to_row_col(index: int, cols: int) -> tuple[int, int]:
    return int(index // cols), int(index % cols)


def _row_col_to_index(row: int, col: int, cols: int) -> int:
    return int(row * cols + col)


def four_adjacent_indices(index: int, rows: int, cols: int) -> list[int]:
    """Return 4-neighbor control-point indices for a flat row-major grid index."""
    row, col = _index_to_row_col(index, cols)
    neighbors: list[int] = []
    if col + 1 < cols:
        neighbors.append(_row_col_to_index(row, col + 1, cols))
    if col - 1 >= 0:
        neighbors.append(_row_col_to_index(row, col - 1, cols))
    if row + 1 < rows:
        neighbors.append(_row_col_to_index(row + 1, col, cols))
    if row - 1 >= 0:
        neighbors.append(_row_col_to_index(row - 1, col, cols))
    return neighbors


def create_grid_spacing_layout(
        target_points: NDArray[np.floating],
        grid_dims: NDArray[np.integer] | Sequence[int],
        grid_spacing: NDArray[np.floating] | Sequence[float],
) -> Layout:
    """Create a 4-neighbor Layout with axis-aligned rest offsets from *grid_spacing*.

    Rest offsets are replaced by :func:`set_local_similarity_rest_offsets` before
    a masked propagation wave.
    """
    points = np.asarray(target_points, dtype=np.float64)
    rows = int(grid_dims[0])
    cols = int(grid_dims[1])
    expected = rows * cols
    if points.shape[0] != expected:
        raise ValueError(
            f"target_points length {points.shape[0]} does not match grid_dims {rows}x{cols}")

    spacing = np.asarray(grid_spacing, dtype=np.float64).reshape(2)
    layout = Layout()
    for i in range(expected):
        layout.CreateNode(i, points[i].copy())

    for row in range(rows):
        for col in range(cols):
            i = _row_col_to_index(row, col, cols)
            if col + 1 < cols:
                j = _row_col_to_index(row, col + 1, cols)
                layout.SetOffset(i, j, offset=np.array([0.0, float(spacing[1])]), weight=1.0)
            if row + 1 < rows:
                j = _row_col_to_index(row + 1, col, cols)
                layout.SetOffset(i, j, offset=np.array([float(spacing[0]), 0.0]), weight=1.0)
    return layout


def sync_layout_positions(layout: Layout, target_points: NDArray[np.floating]) -> None:
    """Copy *target_points* into every Layout node Position."""
    points = np.asarray(target_points, dtype=np.float64)
    for node_id, node in layout.nodes.items():
        node.Position = points[int(node_id)].copy()


def set_local_similarity_rest_offsets(
        layout: Layout,
        target_points: NDArray[np.floating],
        fixed_mask: NDArray[np.bool_],
        grid_dims: NDArray[np.integer] | Sequence[int],
        grid_spacing: NDArray[np.floating] | Sequence[float],
) -> None:
    """Set spring rest offsets from nearby fixed–fixed pairs of the same lattice direction.

    For each right/down edge:
    - both endpoints fixed → rest = current Target delta (zero tension on anchors)
    - otherwise → nearest same-direction fixed–fixed vector (lattice distance from edge midpoint)
    - no fixed–fixed sample → axis-aligned *grid_spacing*
    """
    points = np.asarray(target_points, dtype=np.float64)
    fixed = np.asarray(fixed_mask, dtype=bool)
    rows = int(grid_dims[0])
    cols = int(grid_dims[1])
    spacing = np.asarray(grid_spacing, dtype=np.float64).reshape(2)

    right_samples: list[tuple[float, float, NDArray[np.floating]]] = []
    down_samples: list[tuple[float, float, NDArray[np.floating]]] = []

    for row in range(rows):
        for col in range(cols):
            i = _row_col_to_index(row, col, cols)
            if col + 1 < cols:
                j = _row_col_to_index(row, col + 1, cols)
                if fixed[i] and fixed[j]:
                    mid_r = row + 0.0
                    mid_c = col + 0.5
                    right_samples.append((mid_r, mid_c, points[j] - points[i]))
            if row + 1 < rows:
                j = _row_col_to_index(row + 1, col, cols)
                if fixed[i] and fixed[j]:
                    mid_r = row + 0.5
                    mid_c = col + 0.0
                    down_samples.append((mid_r, mid_c, points[j] - points[i]))

    right_fallback = np.array([0.0, float(spacing[1])], dtype=np.float64)
    down_fallback = np.array([float(spacing[0]), 0.0], dtype=np.float64)

    # Free edges per direction, as (i, j, mid_r, mid_c), resolved in one batched query below.
    right_free: list[tuple[int, int, float, float]] = []
    down_free: list[tuple[int, int, float, float]] = []

    for row in range(rows):
        for col in range(cols):
            i = _row_col_to_index(row, col, cols)
            if col + 1 < cols:
                j = _row_col_to_index(row, col + 1, cols)
                if fixed[i] and fixed[j]:
                    layout.SetOffset(i, j, offset=points[j] - points[i], weight=1.0)
                else:
                    right_free.append((i, j, row + 0.0, col + 0.5))
            if row + 1 < rows:
                j = _row_col_to_index(row + 1, col, cols)
                if fixed[i] and fixed[j]:
                    layout.SetOffset(i, j, offset=points[j] - points[i], weight=1.0)
                else:
                    down_free.append((i, j, row + 0.5, col + 0.0))

    for free_edges, samples, fallback in (
            (right_free, right_samples, right_fallback),
            (down_free, down_samples, down_fallback)):
        rests = _nearest_sample_vectors(free_edges, samples, fallback)
        for (i, j, _, _), rest in zip(free_edges, rests):
            layout.SetOffset(i, j, offset=rest, weight=1.0)


def _nearest_sample_vectors(
        free_edges: list[tuple[int, int, float, float]],
        samples: list[tuple[float, float, NDArray[np.floating]]],
        fallback: NDArray[np.floating],
) -> list[NDArray[np.floating]]:
    """Return, for each free edge midpoint, the vector of the nearest fixed–fixed sample.

    Ties go to the earliest sample in row-major order, as the linear scan this replaces did.
    That scan was O(edges × samples) and took 12.6 s on a 126×126 grid, inside the relax wave
    Pyre runs after every registration and drag; the KD-tree makes it O(edges log samples).
    Midpoints are half-integers, so squared distances are exact and ties are exact too.
    """
    if not free_edges:
        return []
    if not samples:
        return [fallback.copy() for _ in free_edges]
    from scipy.spatial import cKDTree

    sample_mids = np.array([(sr, sc) for sr, sc, _ in samples], dtype=np.float64)
    sample_vecs = np.array([vec for _, _, vec in samples], dtype=np.float64)
    edge_mids = np.array([(mr, mc) for _, _, mr, mc in free_edges], dtype=np.float64)
    tree = cKDTree(sample_mids)
    dist, _ = tree.query(edge_mids, k=1)
    # Every sample at the nearest distance, so the lowest index can win the tie.
    tied = tree.query_ball_point(edge_mids, r=dist * (1.0 + 1e-9) + 1e-9)
    return [sample_vecs[min(candidates)].copy() for candidates in tied]


def propagate_masked_grid_positions(
        target_points: NDArray[np.floating],
        fixed_mask: NDArray[np.bool_],
        seed_indices: Iterable[int],
        grid_dims: NDArray[np.integer] | Sequence[int],
        grid_spacing: NDArray[np.floating] | Sequence[float],
        layout: Layout | None = None,
        *,
        should_cancel: Callable[[], bool] | None = None,
) -> NDArray[np.floating]:
    """Settle the free nodes reachable from *seed_indices* at spring equilibrium; return new TargetPoints.

    Fixed nodes and seeds hold their positions. Every free node connected to a seed through
    free nodes moves to where its springs balance: for each free node i,
    sum_j w_ij * (p_j - p_i - rest_ij) = 0 over its 4-neighbours j, with the rest offsets of
    :func:`set_local_similarity_rest_offsets`. That is the stable state repeated
    :meth:`Layout.RelaxNode` sweeps converge to, solved in one sparse linear solve, so one
    request leaves nothing for a second one to move. Free nodes not connected to a seed are
    unchanged.

    Cooperative cancel: when *should_cancel* returns True before the solve, the input
    positions are returned unchanged.
    """
    points = np.asarray(target_points, dtype=np.float64).copy()
    fixed = np.asarray(fixed_mask, dtype=bool)
    rows = int(grid_dims[0])
    cols = int(grid_dims[1])
    n = rows * cols
    if points.shape[0] != n or fixed.shape[0] != n:
        raise ValueError("target_points and fixed_mask must match grid_dims product")

    if not np.any(~fixed):
        return points

    seeds = sorted({int(i) for i in seed_indices if 0 <= int(i) < n})
    if not seeds:
        return points

    pinned = fixed.copy()
    pinned[seeds] = True

    # Free nodes reachable from a seed through free nodes.
    reached = np.zeros(n, dtype=bool)
    queue: deque[int] = deque(seeds)
    while queue:
        node_id = queue.popleft()
        for neighbor in four_adjacent_indices(node_id, rows, cols):
            if not pinned[neighbor] and not reached[neighbor]:
                reached[neighbor] = True
                queue.append(neighbor)
    if not np.any(reached):
        return points
    if should_cancel is not None and should_cancel():
        return points

    if layout is None:
        layout = create_grid_spacing_layout(points, grid_dims, grid_spacing)
    else:
        sync_layout_positions(layout, points)
    set_local_similarity_rest_offsets(layout, points, fixed, grid_dims, grid_spacing)

    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    unknowns = np.flatnonzero(reached)
    column = np.full(n, -1, dtype=np.int64)
    column[unknowns] = np.arange(unknowns.size)
    a_rows: list[int] = []
    a_cols: list[int] = []
    a_vals: list[float] = []
    rhs = np.zeros((unknowns.size, 2), dtype=np.float64)
    for k, i in enumerate(unknowns):
        offsets = layout.nodes[int(i)].OffsetArray  # rows of [neighbour ID, rest y, rest x, weight]
        total_weight = 0.0
        for neighbor_id, rest_y, rest_x, weight in offsets:
            j = int(neighbor_id)
            total_weight += weight
            rhs[k] -= weight * np.array((rest_y, rest_x))
            if reached[j]:
                a_rows.append(k)
                a_cols.append(int(column[j]))
                a_vals.append(-weight)
            else:
                # A pinned neighbour, or a free one cut off from the seeds, keeps its position.
                rhs[k] += weight * points[j]
        a_rows.append(k)
        a_cols.append(k)
        a_vals.append(total_weight)
    system = coo_matrix((a_vals, (a_rows, a_cols)), shape=(unknowns.size, unknowns.size)).tocsr()
    solved = spsolve(system, rhs)
    points[unknowns] = np.asarray(solved, dtype=np.float64).reshape(unknowns.size, 2)
    return points


def build_fixed_mask_for_grid(
        grid: IGrid,
        min_unmasked: float,
        source_mask: NDArray[np.bool_] | None = None,
        target_mask: NDArray[np.bool_] | None = None,
        source_ok: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Classify grid control points as fixed using cell unmasked fractions."""
    return classify_fixed_grid_points(
        source_points=np.asarray(grid.SourcePoints, dtype=np.float64),
        target_points=np.asarray(grid.TargetPoints, dtype=np.float64),
        cell_size=grid.cell_size,
        min_unmasked=min_unmasked,
        source_mask=source_mask,
        target_mask=target_mask,
        source_ok=source_ok,
    )
