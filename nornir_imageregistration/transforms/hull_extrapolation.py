"""Extrapolate a control-point warp outside its hull, continuing linearly from the nearest hull edge.

Mesh and grid transforms are piecewise affine inside the convex hull of their control
points and fall back to an RBF outside it. For image warping (assembly, STOS overlays)
that RBF was the cost: RC2 Grid32 overlays spent most of each worker in
``OneWayRBFTransform._GetMatrixWeightSums`` for the pixels outside the hull, a cost that
grows with pixels times control points (2026-11-02). James chose a linear continuation from
the nearest hull triangle for warping instead (2026-11-02).

A point outside the hull maps to the mesh's value at its nearest point on the hull, plus its
offset from there through the linear part of the affine fitted (least squares) to the control
points around that hull edge: the vertices of every triangle touching the edge's ends. So the
warp matches the mesh exactly on the boundary, continues linearly past it, and reproduces a
globally affine transform exactly. The neighbourhood fit replaces the hull triangle's own affine
(2026-12-24): a sliver hull triangle (nearly collinear vertices) has a near-singular affine that
threw everything past its edge toward infinity (RC2 148-147: scale 85,000, Pyre streaks).

Registration and point transforms keep the RBF fallback; only the image warping path in
``assemble.write_to_target_roi_coords`` and Pyre's display use this.

Host-only: SciPy Delaunay and cKDTree.
"""

from __future__ import annotations

import threading
import weakref

import numpy as np
import scipy.spatial
from numpy.typing import NDArray

# Hull edges checked exactly per point, after a KD-tree over edge midpoints proposes them.
_CANDIDATE_EDGES = 8
_CHUNK_POINTS = 1 << 20
# Unknowns of a 2-D affine (2x2 linear part and offset): a fit needs this many independent control points.
_AFFINE_RANK = 3


class HullAffineExtrapolator:
    """Maps points outside the hull of *from_points* linearly onward from the nearest hull edge.

    *from_points* and *to_points* are matching ``(N, 2)`` control points in (Y, X).
    """

    _edge_starts: NDArray[np.float64]
    _edge_vectors: NDArray[np.float64]
    _edge_lengths_sq: NDArray[np.float64]
    _edge_to_starts: NDArray[np.float64]
    _edge_to_vectors: NDArray[np.float64]
    _linear: NDArray[np.float64]
    _midpoint_tree: scipy.spatial.cKDTree

    def __init__(self, from_points: NDArray[np.floating], to_points: NDArray[np.floating]) -> None:
        from_points = np.asarray(from_points, dtype=np.float64).reshape(-1, 2)
        to_points = np.asarray(to_points, dtype=np.float64).reshape(-1, 2)
        triangulation = scipy.spatial.Delaunay(from_points)

        edges = []
        for simplex, neighbors in zip(triangulation.simplices, triangulation.neighbors):
            for k in range(3):
                if neighbors[k] == -1:  # the edge opposite vertex k is on the hull
                    edges.append([v for j, v in enumerate(simplex) if j != k])
        edges_arr = np.asarray(edges)
        starts_arr = from_points[edges_arr[:, 0]]
        self._edge_starts = starts_arr
        self._edge_vectors = from_points[edges_arr[:, 1]] - starts_arr
        self._edge_lengths_sq = np.maximum(np.einsum('ij,ij->i', self._edge_vectors, self._edge_vectors), 1e-300)
        self._midpoint_tree = scipy.spatial.cKDTree(starts_arr + self._edge_vectors / 2.0)
        # The mesh is linear along a hull edge, so its value there interpolates the edge's ends.
        self._edge_to_starts = to_points[edges_arr[:, 0]]
        self._edge_to_vectors = to_points[edges_arr[:, 1]] - self._edge_to_starts

        global_linear = _least_squares_affine(from_points, to_points)[:2]
        linear = np.empty((len(edges_arr), 2, 2), dtype=np.float64)
        for i, edge in enumerate(edges_arr):
            touching = np.isin(triangulation.simplices, edge).any(axis=1)
            vertices = np.unique(triangulation.simplices[touching])
            fit = _least_squares_affine(from_points[vertices], to_points[vertices])
            linear[i] = global_linear if fit is None else fit[:2]
        self._linear = linear

    def __call__(self, points: NDArray[np.floating]) -> NDArray[np.float64]:
        """Map *points* (``(M, 2)``, Y X) onward from their nearest hull edge."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        out = np.empty_like(points)
        k = min(_CANDIDATE_EDGES, len(self._edge_starts))
        rows = np.arange(min(points.shape[0], _CHUNK_POINTS))
        for start in range(0, points.shape[0], _CHUNK_POINTS):
            chunk = points[start:start + _CHUNK_POINTS]
            n = chunk.shape[0]
            _, candidates = self._midpoint_tree.query(chunk, k=k)
            candidates = candidates.reshape(n, k)
            # Exact distance from each point to each candidate segment.
            rel = chunk[:, None, :] - self._edge_starts[candidates]
            vec = self._edge_vectors[candidates]
            t = np.clip(np.einsum('pkd,pkd->pk', rel, vec) / self._edge_lengths_sq[candidates], 0.0, 1.0)
            nearest = rel - t[..., None] * vec
            pick = np.argmin(np.einsum('pkd,pkd->pk', nearest, nearest), axis=1)
            best = candidates[rows[:n], pick]
            t_best = t[rows[:n], pick][:, None]
            offset = nearest[rows[:n], pick]  # from the nearest hull point to the query, in *from* space
            on_hull = self._edge_to_starts[best] + t_best * self._edge_to_vectors[best]
            out[start:start + n] = on_hull + np.einsum('pi,pij->pj', offset, self._linear[best])
        return out


def _least_squares_affine(from_points: NDArray[np.float64],
                          to_points: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Affine ``(3, 2)`` best mapping *from_points* onto *to_points*, applied as ``[y, x, 1] @ A``.

    None when the points do not determine an affine (fewer than three, or collinear).
    """
    homogeneous = np.hstack((from_points, np.ones((len(from_points), 1))))
    affine, _, rank, _ = np.linalg.lstsq(homogeneous, to_points, rcond=None)
    return affine if rank == _AFFINE_RANK else None


_lock = threading.Lock()
_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_forward_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def inverse_extrapolator(transform) -> HullAffineExtrapolator:
    """Target -> source extrapolator for *transform*, built once per transform and set of points."""
    return _cached_extrapolator(_cache, transform, forward=False)


def forward_extrapolator(transform) -> HullAffineExtrapolator:
    """Source -> target extrapolator for *transform*, built once per transform and set of points.

    Pyre maps mesh points this way for display and cursor mapping (2026-11-03);
    registration keeps the RBF fallback.
    """
    return _cached_extrapolator(_forward_cache, transform, forward=True)


def _cached_extrapolator(cache: weakref.WeakKeyDictionary, transform, *, forward: bool) -> HullAffineExtrapolator:
    target = np.asarray(_host(transform.TargetPoints), dtype=np.float64)
    source = np.asarray(_host(transform.SourcePoints), dtype=np.float64)
    signature = (target.shape, hash(target.tobytes()), hash(source.tobytes()))
    with _lock:
        cached = cache.get(transform)
        if cached is not None and cached[0] == signature:
            return cached[1]
    extrapolator = HullAffineExtrapolator(source, target) if forward else HullAffineExtrapolator(target, source)
    with _lock:
        cache[transform] = (signature, extrapolator)
    return extrapolator


def supports_hull_extrapolation(transform) -> bool:
    """True for mesh and grid transforms whose outside-hull fallback is an RBF."""
    name = type(transform).__name__
    return ('WithRBFFallback' in name and hasattr(transform, 'TargetPoints')
            and hasattr(transform, 'SourcePoints'))


def _host(array):
    get = getattr(array, 'get', None)
    return get() if callable(get) else array
