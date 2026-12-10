import logging
from typing import Any, cast

import numpy as np

try:
    import cupy as cp
except ModuleNotFoundError:
    import nornir_imageregistration.cupy_thunk as cp
except ImportError:
    import nornir_imageregistration.cupy_thunk as cp

# Optional: older CuPy / builds may lack cupyx.scipy.interpolate (use SciPy on CPU below).
cuRegularGridInterpolator: Any | None = None
cuRBFInterpolator: Any | None = None
cuLinearNDInterpolator: Any | None = None
try:
    from cupyx.scipy.interpolate import RegularGridInterpolator as cuRegularGridInterpolator
    from cupyx.scipy.interpolate import RBFInterpolator as cuRBFInterpolator
    from cupyx.scipy.interpolate import LinearNDInterpolator as cuLinearNDInterpolator
except ImportError:
    pass

from numpy.typing import NDArray
import scipy
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator

try:
    from scipy.interpolate import RBFInterpolator as SciPyRBFInterpolator
except ImportError:
    SciPyRBFInterpolator = None
import scipy.spatial

import nornir_imageregistration
from nornir_imageregistration.env_flags import env_flag, is_basic_falsey, is_basic_truthy
from nornir_imageregistration.nearest_neighbor import build_nearest_neighbor_index
from nornir_imageregistration.grid_subdivision import ITKGridDivision
from nornir_imageregistration.transforms import float_to_shortest_string
from nornir_imageregistration.transforms.controlpointbase import (
    ControlPointBase,
    ControlPointBase_GPUComponent,
    _select_point_pairs_in_rect,
)
from .base import ITransformScaling, ITransformRelativeScaling, \
    ITransformTranslation, \
    TransformType, ITransformTargetRotation, ITargetSpaceControlPointEdit, IGridTransform, \
    ITriangulatedTargetSpace

_logger = logging.getLogger(__name__)


def itk_control_point_strings(points: NDArray) -> list[str]:
    """``" X Y"`` for each control point's target position, as ``ToITKString`` writes them.

    One host copy, then Python floats: iterating a CuPy array row by row read every
    element from the device, and MoveMosaicsToZeroOrigin spent ~4-5 s per RC3 section
    in it (srv, 2026-11-02). Python floats format exactly as the NumPy/CuPy scalars did.
    """
    target_yx = nornir_imageregistration.EnsureNumpyArray(points)[:, :2].tolist()
    return [f" {float_to_shortest_string(x, 3)} {float_to_shortest_string(y, 3)}" for y, x in target_yx]


def _itk_image_size_string(size: float) -> str:
    """The image width or height ``ToITKString`` writes, from which ``ParseGridTransform`` rebuilds the lattice.

    Integer sizes (every unscaled grid; its lattice extent is the image size to within rounding) keep the ``:g``
    text they always had. A scaled grid can have a fractional size (Scale(1/3) of 301 px is 100.333...), where
    ``:g``'s six significant digits would move the reloaded lattice, so it gets six decimal places instead.
    """
    if abs(size - round(size)) <= 1e-6:
        return f"{size:g}"
    return float_to_shortest_string(size, 6)


def _grid_on_current_targets(grid: ITKGridDivision, target_points: NDArray[np.floating]) -> ITKGridDivision:
    """Return *grid* if it holds *target_points*, otherwise a copy on the same lattice that does.

    A grid transform keeps its target points in ``_points``; the grid's own copy went stale after Scale,
    ScaleFixed, TranslateFixed, RotateTargetPoints and target edits, and readers of ``transform.grid`` (the refine
    preview snapshot, AddTransforms) rebuilt transforms from it. When nothing moved the same object comes back,
    so an unscaled, unedited transform's grid is untouched. Accepts NumPy or CuPy; the copy follows
    *target_points*.
    """
    grid_targets = grid.TargetPoints
    if grid_targets is not None and grid_targets.shape == target_points.shape:
        # The two can sit on different backends (GridTransform keeps host points over a grid whose targets
        # stayed on the device, e.g. after AddTransforms under CuPy), so compare on target_points' backend.
        xp = cp.get_array_module(target_points)
        if xp is np:
            grid_targets = nornir_imageregistration.EnsureNumpyArray(grid_targets)
        else:
            grid_targets = nornir_imageregistration.EnsureCupyArray(grid_targets)
        if bool(xp.array_equal(grid_targets, target_points)):
            return grid
    return grid.WithTargetPoints(target_points.copy())


def _assemble_inverse_use_scipy() -> bool:
    """When True on CuPy, evaluate grid inverse interpolators with SciPy on the host instead of on the GPU.

    Both settings triangulate with Qhull on the host, as NumPy runs do, so they map every pixel through the
    same triangles. Default (unset ``NORNIR_ASSEMBLE_INVERSE_SCIPY``): ``_HostDelaunayDeviceLinearND`` evaluates
    on the GPU; its NaN pattern matches SciPy's exactly and its values bit for bit, apart from points on an edge
    two triangles share (differences below 1e-11 px). ``NORNIR_ASSEMBLE_INVERSE_SCIPY=1``: SciPy evaluates on the
    host and the coordinates are uploaded, which is slower at fine levels.

    **Measured** (RC2 0011 Raw8, 130 Grid tiles, RTX 4500 Ada, 2026-12-09): CuPy vs NumPy assembly at level 4
    leaves 864 of 109 M pixels different (860 by one code, cubic-spline rounding; 4 by more, seam ties), and the
    masks are identical. Medians, whole section, levels 16 / 8 / 4: NumPy 1.4 / 2.5 / 6.8 s; CuPy 1.4 / 1.4 /
    1.8 s. The previous default, cupyx's own Delaunay, triangulated differently, cost about 18 ms per tile in
    kernel launches (4.3 / 4.1 / 4.7 s) and, until 1e1c020, truncated integer queries to whole pixels: 18% of
    codes matched NumPy, not the "±1 DN" this docstring used to claim.
    """
    raw = env_flag('NORNIR_ASSEMBLE_INVERSE_SCIPY')
    if is_basic_falsey(raw):
        return False
    if is_basic_truthy(raw):
        return True
    # When inverse-scipy is unset, stay on CuPy even if grid extrapolation is on.
    if is_basic_truthy(env_flag('NORNIR_ASSEMBLE_GRID_EXTRAPOLATE')):
        return False
    return False


def _is_cupy_degenerate_triangulation_error(exc: BaseException) -> bool:
    """Return True when cupyx Delaunay rejected control points as degenerate or coplanar."""
    if not isinstance(exc, ValueError):
        return False
    message = str(exc).lower()
    return 'degenerate' in message or 'coplanar' in message


def _orient2d(points: NDArray[np.floating], simplices: NDArray[np.integer]) -> NDArray[np.floating]:
    """Signed parallelogram area for each triangle (positive = CCW)."""
    a = points[simplices[:, 0]]
    b = points[simplices[:, 1]]
    c = points[simplices[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def _incircle2d(
        a: NDArray[np.floating],
        b: NDArray[np.floating],
        c: NDArray[np.floating],
        d: NDArray[np.floating],
) -> NDArray[np.floating]:
    """InCircle determinant; positive when *d* is inside circumcircle of CCW triangle abc."""
    ad = a - d
    bd = b - d
    cd = c - d
    return (
            (ad[:, 0] * ad[:, 0] + ad[:, 1] * ad[:, 1]) * (bd[:, 0] * cd[:, 1] - bd[:, 1] * cd[:, 0])
            - (bd[:, 0] * bd[:, 0] + bd[:, 1] * bd[:, 1]) * (ad[:, 0] * cd[:, 1] - ad[:, 1] * cd[:, 0])
            + (cd[:, 0] * cd[:, 0] + cd[:, 1] * cd[:, 1]) * (ad[:, 0] * bd[:, 1] - ad[:, 1] * bd[:, 0])
    )


def delaunay_topology_still_valid(
        points: NDArray[np.floating],
        simplices: NDArray[np.integer],
        neighbors: NDArray[np.integer],
        *,
        orient_eps: float = 1e-14,
        incircle_eps: float = 1e-12,
) -> bool:
    """Return True when *simplices* remain a non-inverted Delaunay triangulation of *points*.

    Cost is O(number of triangles): orientation of every simplex plus the Lawson
    InCircle test across every internal edge. That is always cheaper than rebuilding
    Delaunay (O(n log n) typical, much worse on near-degenerate TargetPoints), so
    callers should run this whenever a cached triangulation exists — there is no
    useful "too many points moved, skip the check" cutoff.
    """
    pts = np.asarray(points, dtype=np.float64)
    sim = np.asarray(simplices, dtype=np.int64)
    neigh = np.asarray(neighbors, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 2 or sim.ndim != 2 or sim.shape[1] != 3:
        return False
    if not np.all(np.isfinite(pts)):
        return False

    orient = _orient2d(pts, sim)
    if np.any(np.abs(orient) <= orient_eps):
        return False

    # Normalize to CCW so InCircle sign is consistent.
    sim_ccw = sim.copy()
    cw = orient < 0
    if np.any(cw):
        sim_ccw[cw, 1], sim_ccw[cw, 2] = sim[cw, 2], sim[cw, 1]

    # neighbors[t, i] is the triangle across the edge opposite vertex simplices[t, i].
    for apex_slot in range(3):
        opp = neigh[:, apex_slot]
        internal = opp >= 0
        if not np.any(internal):
            continue
        tri_idx = np.flatnonzero(internal)
        nbr_idx = opp[internal].astype(np.int64, copy=False)
        a = pts[sim_ccw[tri_idx, (apex_slot + 1) % 3]]
        b = pts[sim_ccw[tri_idx, (apex_slot + 2) % 3]]
        c = pts[sim_ccw[tri_idx, apex_slot]]
        # Foreign vertex = the neighbor simplex vertex not shared with this triangle.
        nbr_verts = sim[nbr_idx]
        tri_verts = sim[tri_idx]
        foreign = np.full(tri_idx.shape[0], -1, dtype=np.int64)
        for j in range(3):
            cand = nbr_verts[:, j]
            shared = (
                    (cand == tri_verts[:, 0])
                    | (cand == tri_verts[:, 1])
                    | (cand == tri_verts[:, 2])
            )
            foreign = np.where((foreign < 0) & ~shared, cand, foreign)
        if np.any(foreign < 0):
            return False
        d = pts[foreign]
        if np.any(_incircle2d(a, b, c, d) > incircle_eps):
            return False
    return True


class _FixedSimplicesLinearND:
    """Vector LinearND using predetermined triangles (no Qhull / cupyx Delaunay).

    SciPy's ``Delaunay`` cannot safely accept new vertex coordinates without
    rebuilding ``equations`` / ``find_simplex`` caches, so topology-preserving
    updates bind values through matplotlib's ``Triangulation`` instead.
    """

    tri: Any | None
    _ys: Any
    _xs: Any

    def __init__(
            self,
            points: NDArray[np.floating],
            values: NDArray[np.floating],
            simplices: NDArray[np.integer],
    ) -> None:
        from matplotlib.tri import LinearTriInterpolator, Triangulation

        pts = np.asarray(points, dtype=np.float64)
        vals = np.asarray(values, dtype=np.float64)
        sim = np.asarray(simplices, dtype=np.int32)
        # Control points are (Y, X); matplotlib triangulation is (x, y).
        triang = Triangulation(x=pts[:, 1], y=pts[:, 0], triangles=sim)
        self._ys = LinearTriInterpolator(triang, vals[:, 0])
        self._xs = LinearTriInterpolator(triang, vals[:, 1])
        self.tri = None

    def __call__(self, query: NDArray[np.floating]) -> NDArray[np.floating]:
        q = np.asarray(query, dtype=np.float64)
        single = q.ndim == 1
        if single:
            q = q.reshape(1, 2)
        y_out = np.ma.filled(self._ys(q[:, 1], q[:, 0]), np.nan).astype(np.float64, copy=False)
        x_out = np.ma.filled(self._xs(q[:, 1], q[:, 0]), np.nan).astype(np.float64, copy=False)
        out = np.column_stack([np.asarray(y_out, dtype=np.float64),
                               np.asarray(x_out, dtype=np.float64)])
        return out[0] if single else out


def _linear_nd_from_fixed_simplices(
        points: NDArray[np.floating],
        values: NDArray[np.floating],
        simplices: NDArray[np.integer],
) -> _FixedSimplicesLinearND:
    """Build an inverse interpolator that reuses *simplices* with new vertex coords."""
    return _FixedSimplicesLinearND(points, values, simplices)


def _rebuild_fixedtri_scipy(transform: Any) -> None:
    """Replace ``_fixedtri`` with a fresh SciPy Delaunay of TargetPoints."""
    try:
        target_np = nornir_imageregistration.EnsureNumpyArray(transform.TargetPoints)
        if target_np.shape[0] < 3 or not np.all(np.isfinite(target_np)):
            transform._fixedtri = None
            return
        transform._fixedtri = scipy.spatial.Delaunay(target_np, incremental=False)
    except Exception:
        _logger.debug('SciPy Delaunay rebuild after target edit failed', exc_info=True)
        transform._fixedtri = None


def _fixedtri_kept_across_clear(transform: Any) -> Any | None:
    """Return the cached Delaunay when its simplices remain valid for TargetPoints.

    ``OnTransformChanged`` calls ``ClearDataStructures``, which nulls ``_fixedtri``.
    Run the Lawson check *before* that clear, then assign the returned object back
    onto the transform afterward. Interpolation uses live TargetPoints with
    ``_linear_nd_from_fixed_simplices``, not ``tri.points``.
    """
    tri = getattr(transform, '_fixedtri', None)
    if tri is None:
        return None
    try:
        target_np = nornir_imageregistration.EnsureNumpyArray(transform.TargetPoints)
        if not delaunay_topology_still_valid(target_np, tri.simplices, tri.neighbors):
            return None
        return tri
    except Exception:
        _logger.debug('Failed to preserve fixed triangulation; will rebuild', exc_info=True)
        return None


def _cache_fixedtri_from_inverse(transform: Any, interp: Any, uses_scipy: bool) -> None:
    """Store a SciPy Delaunay on *transform* for later topology-preserving updates."""
    if getattr(transform, '_fixedtri', None) is not None or interp is None:
        return
    try:
        if isinstance(getattr(interp, 'tri', None), scipy.spatial.Delaunay):
            transform._fixedtri = interp.tri
            return
        target_np = nornir_imageregistration.EnsureNumpyArray(transform.TargetPoints)
        transform._fixedtri = scipy.spatial.Delaunay(target_np, incremental=False)
    except Exception:
        _logger.debug('Could not cache fixed triangulation after inverse build', exc_info=True)


def _host_delaunay(
        target_points: NDArray[np.floating],
        source_values: NDArray[np.floating],
) -> tuple[scipy.spatial.Delaunay, NDArray[np.floating]] | None:
    """Qhull Delaunay of the finite *target_points* and their *source_values*; None when Qhull cannot triangulate.

    Accepts NumPy or CuPy; host-only (Qhull).
    """
    try:
        target_np = np.asarray(nornir_imageregistration.EnsureNumpyArray(target_points), dtype=np.float64)
        source_np = np.asarray(nornir_imageregistration.EnsureNumpyArray(source_values), dtype=np.float64)
        valid = np.isfinite(target_np).all(axis=1) & np.isfinite(source_np).all(axis=1)
        if not np.any(valid):
            return None
        return scipy.spatial.Delaunay(target_np[valid]), source_np[valid]
    except (scipy.spatial.QhullError, ValueError) as exc:
        _logger.warning(
            'SciPy LinearNDInterpolator failed (%s); transform queries will return NaN',
            exc,
        )
        return None


def _build_scipy_linear_nd_interpolator(
        target_points: NDArray[np.floating],
        source_values: NDArray[np.floating],
) -> LinearNDInterpolator | None:
    """Build SciPy LinearNDInterpolator; return None when Qhull cannot triangulate."""
    built = _host_delaunay(target_points, source_values)
    if built is None:
        return None
    tri, source_np = built
    return LinearNDInterpolator(tri, source_np)


# One thread per query point. Mirrors SciPy's LinearNDInterpolator (scipy/interpolate/_interpnd.pyx and
# spatial/_qhull.pyx): the same barycentric arithmetic in the same order from the Delaunay's own ``transform``, the
# same inside test (every coordinate within [-eps, 1 + eps], eps = 100 * DBL_EPSILON) and NaN outside the hull.
# Compiled with --fmad=false so no multiply-add is fused and results match the host bit for bit when the same
# triangle is found. The triangle is found through a uniform bin grid (CSR lists of triangles whose bounding box
# touches each bin) instead of SciPy's directed walk; a point on an edge shared by two triangles may take either,
# which changes the result only by rounding.
_LINEAR_ND_KERNEL_SOURCE = r'''
extern "C" __global__
void host_delaunay_linear_nd(const double* query, const long long n,
                             const double* transform, const int* simplices, const double* values,
                             const int* bin_start, const int* bin_tris,
                             const double y0, const double x0, const double inv_bin_h, const double inv_bin_w,
                             const int nbins_y, const int nbins_x, const double eps,
                             double* out)
{
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const double nan = __longlong_as_double(0x7ff8000000000000ULL);
    out[2 * i] = nan;
    out[2 * i + 1] = nan;
    const double py = query[2 * i];
    const double px = query[2 * i + 1];
    const double fy = (py - y0) * inv_bin_h;
    const double fx = (px - x0) * inv_bin_w;
    if (!(fy >= 0.0) || !(fx >= 0.0) || !(fy < (double)nbins_y) || !(fx < (double)nbins_x)) return;
    const int b = (int)fy * nbins_x + (int)fx;
    for (int k = bin_start[b]; k < bin_start[b + 1]; ++k) {
        const int s = bin_tris[k];
        const double* t = transform + 6 * s;
        double c0 = 0.0;
        c0 += t[0] * (py - t[4]);
        c0 += t[1] * (px - t[5]);
        double c1 = 0.0;
        c1 += t[2] * (py - t[4]);
        c1 += t[3] * (px - t[5]);
        double c2 = 1.0;
        c2 -= c0;
        c2 -= c1;
        if (!(-eps <= c0 && c0 <= 1.0 + eps && -eps <= c1 && c1 <= 1.0 + eps && -eps <= c2 && c2 <= 1.0 + eps))
            continue;
        const int* v = simplices + 3 * s;
        double oy = 0.0;
        double ox = 0.0;
        oy = oy + c0 * values[2 * v[0]];
        ox = ox + c0 * values[2 * v[0] + 1];
        oy = oy + c1 * values[2 * v[1]];
        ox = ox + c1 * values[2 * v[1] + 1];
        oy = oy + c2 * values[2 * v[2]];
        ox = ox + c2 * values[2 * v[2] + 1];
        out[2 * i] = oy;
        out[2 * i + 1] = ox;
        return;
    }
}
'''

_linear_nd_kernel: Any | None = None

#: SciPy's tolerance for a point inside a simplex (``_interpnd.pyx``: ``eps = 100 * DBL_EPSILON``).
_LINEAR_ND_EPS = 100.0 * float(np.finfo(np.float64).eps)


def _get_linear_nd_kernel() -> Any:
    """The compiled point-location and interpolation kernel (compiled once per process)."""
    global _linear_nd_kernel
    if _linear_nd_kernel is None:
        _linear_nd_kernel = cp.RawKernel(  # pyright: ignore[reportAttributeAccessIssue]
            _LINEAR_ND_KERNEL_SOURCE, 'host_delaunay_linear_nd', options=('--fmad=false',))
    return _linear_nd_kernel


class _HostDelaunayDeviceLinearND:
    """Piecewise-linear interpolation over a host Qhull Delaunay, evaluated on the GPU.

    The triangulation is SciPy's (the one NumPy runs use), so CuPy and NumPy map points through the same triangles;
    cupyx's own Delaunay triangulated differently and cost about 18 ms per 64-point tile grid in Python-driven
    kernel launches, against about 0.1 ms for Qhull (RC2 0011 level 16, 2026-12-09). Accepts NumPy or CuPy query
    points (N, 2) in (Y, X) and returns float64 (N, 2) on the query's backend, NaN outside the hull.
    """

    tri: scipy.spatial.Delaunay
    _transform: Any
    _simplices: Any
    _values: Any
    _bin_start: Any
    _bin_tris: Any
    _origin: tuple[float, float]
    _inv_bin: tuple[float, float]
    _nbins: tuple[int, int]

    def __init__(self, tri: scipy.spatial.Delaunay, values: NDArray[np.floating]) -> None:
        self.tri = tri
        transform = np.ascontiguousarray(tri.transform, dtype=np.float64)  # (nsimplex, 3, 2); NaN for flat ones
        simplices = np.ascontiguousarray(tri.simplices, dtype=np.int32)
        nsimplex = simplices.shape[0]
        lo = tri.points.min(axis=0)
        hi = tri.points.max(axis=0)
        span = np.maximum(hi - lo, 1e-12)
        # A point up to eps (in barycentric terms) outside a triangle is inside it, as in SciPy: pad the bins and
        # each triangle's box by a hair more than that, relative to the extent.
        pad = span * 1e-9
        lo = lo - pad
        span = span + 2.0 * pad
        nbins_y = max(1, int(np.ceil(np.sqrt(nsimplex * span[0] / span[1]))))
        nbins_x = max(1, int(np.ceil(nsimplex / nbins_y)))
        inv_bin = (nbins_y / span[0], nbins_x / span[1])
        corners = tri.points[simplices]  # (nsimplex, 3, 2)
        box_lo = (corners.min(axis=1) - pad - lo) * inv_bin
        box_hi = (corners.max(axis=1) + pad - lo) * inv_bin
        by0 = np.clip(np.floor(box_lo[:, 0]).astype(np.int64), 0, nbins_y - 1)
        bx0 = np.clip(np.floor(box_lo[:, 1]).astype(np.int64), 0, nbins_x - 1)
        by1 = np.clip(np.floor(box_hi[:, 0]).astype(np.int64), 0, nbins_y - 1)
        bx1 = np.clip(np.floor(box_hi[:, 1]).astype(np.int64), 0, nbins_x - 1)
        ny = by1 - by0 + 1
        nx = bx1 - bx0 + 1
        counts = ny * nx
        owner = np.repeat(np.arange(nsimplex, dtype=np.int64), counts)
        offset = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
        nx_rep = np.repeat(nx, counts)
        bins = (np.repeat(by0, counts) + offset // nx_rep) * nbins_x + np.repeat(bx0, counts) + offset % nx_rep
        order = np.argsort(bins, kind='stable')  # within a bin, triangles keep Qhull's order
        bin_start = np.zeros(nbins_y * nbins_x + 1, dtype=np.int32)
        np.cumsum(np.bincount(bins, minlength=nbins_y * nbins_x), out=bin_start[1:])

        self._transform = cp.asarray(transform.reshape(nsimplex, 6))
        self._simplices = cp.asarray(simplices)
        self._values = cp.asarray(np.ascontiguousarray(values, dtype=np.float64))
        self._bin_start = cp.asarray(bin_start)
        self._bin_tris = cp.asarray(owner[order].astype(np.int32))
        self._origin = (float(lo[0]), float(lo[1]))
        self._inv_bin = (float(inv_bin[0]), float(inv_bin[1]))
        self._nbins = (nbins_y, nbins_x)

    def __call__(self, points: NDArray) -> NDArray[np.floating]:
        host = cp.get_array_module(points) is np
        query = cp.ascontiguousarray(cp.asarray(points, dtype=cp.float64).reshape(-1, 2))
        n = int(query.shape[0])
        out = cp.empty((n, 2), dtype=cp.float64)
        if n > 0:
            threads = 256
            _get_linear_nd_kernel()(
                ((n + threads - 1) // threads,), (threads,),
                (query, np.int64(n), self._transform, self._simplices, self._values, self._bin_start,
                 self._bin_tris, np.float64(self._origin[0]), np.float64(self._origin[1]),
                 np.float64(self._inv_bin[0]), np.float64(self._inv_bin[1]), np.int32(self._nbins[0]),
                 np.int32(self._nbins[1]), np.float64(_LINEAR_ND_EPS), out))
        return nornir_imageregistration.EnsureNumpyArray(out) if host else out


_scipy_interpolators_only: bool = False


def use_scipy_interpolators_in_this_process() -> None:
    """Build every LinearNDInterpolator of this process with SciPy (host), never CuPy.

    Process-pool workers run NumPy by design (the parent uploads their results). Without this each worker that can
    import CuPy opens its own CUDA context and holds a device triangulation, so GPU memory grows with the worker
    count until the card is full (RC3 Mosaic grid prewarp, RTX 4500 Ada 24 GB).
    """
    global _scipy_interpolators_only
    _scipy_interpolators_only = True


def host_only_process() -> bool:
    """True when this process was switched to host (NumPy/SciPy) arrays by use_scipy_interpolators_in_this_process."""
    return _scipy_interpolators_only


def _build_linear_nd_interpolator(
        target_points: NDArray[np.floating],
        source_values: NDArray[np.floating],
        *,
        force_scipy: bool = False,
) -> tuple[Any | None, bool]:
    """Build a piecewise-linear interpolator over *target_points*; return it and whether it runs on the host.

    Both backends triangulate on the host with Qhull. With CuPy available (and not *force_scipy* or a host-only
    process) the interpolation runs on the GPU (``_HostDelaunayDeviceLinearND``); otherwise SciPy's
    ``LinearNDInterpolator`` runs it on the host. None when Qhull cannot triangulate (queries return NaN).
    """
    if force_scipy or _scipy_interpolators_only or cuLinearNDInterpolator is None:
        return _build_scipy_linear_nd_interpolator(target_points, source_values), True

    built = _host_delaunay(target_points, source_values)
    if built is None:
        return None, True
    tri, source_np = built
    return _HostDelaunayDeviceLinearND(tri, source_np), False


def _inverse_transform_with_linear_nd_fallback(
        transform: Any,
        points: NDArray[np.floating],
        *,
        scipy_flag_attr: str,
        interpolator_property: str,
        output_dtype: Any,
        target_points_attr: str = 'TargetPoints',
        source_points_attr: str = 'SourcePoints',
) -> NDArray[np.floating]:
    """Run inverse transform with optional SciPy fallback after CuPy triangulation failure."""
    private_attr = f'_{interpolator_property}'
    retried = False
    while True:
        interp = getattr(transform, interpolator_property)
        uses_scipy = bool(getattr(transform, scipy_flag_attr, False))
        if uses_scipy:
            points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
        else:
            points = nornir_imageregistration.EnsurePointsAre2DCuPyArray(points)
        if interp is None:
            if uses_scipy:
                trans_points = np.empty(points.shape, dtype=output_dtype or np.float64)
                trans_points[:] = np.nan
                return trans_points
            trans_points = cp.empty(points.shape, dtype=output_dtype)
            trans_points[:] = cp.nan
            return trans_points

        try:
            if uses_scipy:
                trans_points = interp(points)
                if output_dtype is not None and output_dtype is not points.dtype:
                    trans_points = trans_points.astype(output_dtype, copy=False)
                return trans_points
            result = interp(points)
            if output_dtype is not None:
                return result.astype(output_dtype, copy=False)
            return result
        except ValueError as exc:
            if (not retried and not getattr(transform, scipy_flag_attr)
                    and _is_cupy_degenerate_triangulation_error(exc)):
                retried = True
                interp, uses_scipy = _build_linear_nd_interpolator(
                    getattr(transform, target_points_attr),
                    getattr(transform, source_points_attr),
                    force_scipy=True,
                )
                setattr(transform, private_attr, interp)
                setattr(transform, scipy_flag_attr, uses_scipy)
                continue
            # Non-retryable ValueError (e.g. Qhull): soft-fail below.

        log = logging.getLogger(str(transform.__class__))
        log.warning("Could not transform points: " + str(points))
        setattr(transform, private_attr, None)
        if uses_scipy:
            trans_points = np.empty(points.shape, dtype=output_dtype or np.float64)
            trans_points[:] = np.nan
            return trans_points
        trans_points = cp.empty(points.shape, dtype=output_dtype)
        trans_points[:] = cp.nan
        return trans_points


def _forward_transform_with_linear_nd_fallback(
        transform: Any,
        points: NDArray[np.floating],
        *,
        scipy_flag_attr: str,
        interpolator_property: str,
        output_dtype: Any,
        target_points_attr: str = 'SourcePoints',
        source_points_attr: str = 'TargetPoints',
) -> NDArray[np.floating]:
    """Run forward transform with optional SciPy fallback after CuPy triangulation failure."""
    points = nornir_imageregistration.EnsurePointsAre2DCuPyArray(points)
    private_attr = f'_{interpolator_property}'
    retried = False
    while True:
        interp = getattr(transform, interpolator_property)
        if interp is None:
            trans_points = cp.empty(points.shape, dtype=output_dtype)
            trans_points[:] = cp.nan
            return trans_points

        try:
            if getattr(transform, scipy_flag_attr):
                pn = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
                trans_points = interp(pn).astype(output_dtype, copy=False)
                return cp.asarray(trans_points)
            return interp(points).astype(output_dtype, copy=False)
        except ValueError as exc:
            if (not retried and not getattr(transform, scipy_flag_attr)
                    and _is_cupy_degenerate_triangulation_error(exc)):
                retried = True
                interp, uses_scipy = _build_linear_nd_interpolator(
                    getattr(transform, target_points_attr),
                    getattr(transform, source_points_attr),
                    force_scipy=True,
                )
                setattr(transform, private_attr, interp)
                setattr(transform, scipy_flag_attr, uses_scipy)
                continue
            # Non-retryable ValueError (e.g. Qhull): soft-fail below.

        log = logging.getLogger(str(transform.__class__))
        log.warning("Could not transform points: " + str(points))
        setattr(transform, private_attr, None)
        trans_points = cp.empty(points.shape, dtype=output_dtype)
        trans_points[:] = cp.nan
        return trans_points


def _grid_point_pairs_in_rect(point_pairs: NDArray[np.floating], query_yx: NDArray[np.floating],
                              bounds: nornir_imageregistration.Rectangle | NDArray[np.floating]):
    """Return rows of *point_pairs* whose *query_yx* lie inside *bounds* (inclusive), or None.

    Grid transforms compare in float64, as the per-point ``Rectangle.contains`` loop they used
    before did: the query is widened on its own backend so the float64 bounds are not rounded to
    the control points' float32 (see ``_select_point_pairs_in_rect``).
    """
    return _select_point_pairs_in_rect(point_pairs, query_yx.astype(np.float64), bounds)


class GridTransform(ITransformScaling, ITransformRelativeScaling, ITransformTranslation,
                    ITransformTargetRotation, ITargetSpaceControlPointEdit,
                    IGridTransform, ITriangulatedTargetSpace, ControlPointBase):
    # True after anything may have moved the target points; the grid property then brings the grid's copy in step.
    _grid_targets_stale: bool = True

    @property
    def type(self) -> TransformType:
        return TransformType.GRID

    @property
    def grid(self) -> ITKGridDivision:
        """The source lattice, holding this transform's current target points."""
        if self._grid_targets_stale:
            self._grid = _grid_on_current_targets(self._grid, self.TargetPoints)
            self._grid_targets_stale = False
        return self._grid

    @property
    def grid_dims(self) -> tuple[int, int]:
        rows, cols = self._grid.grid_dims
        return int(rows), int(cols)

    def Load(self, TransformString: str, pixelSpacing=None):
        """
        Creates an instance of the transform from the TransformString
        """
        return nornir_imageregistration.transforms.factory.LoadTransform(TransformString, pixelSpacing)

    def __getstate__(self):
        odict = {'_points': self._points,
                 '_grid': self._grid}

        return odict

    def __setstate__(self, dictionary):
        self.__dict__.update(dictionary)  # type: ignore[attr-defined]
        self.OnChangeEventListeners = []
        self._ForwardInterpolator = None
        self._InverseInterpolator = None
        self._FixedKDTree = None
        self._WarpedKDTree = None
        self._fixedtri = None
        self.OnTransformChanged()

    def __init__(self,
                 grid: ITKGridDivision):

        self._grid = grid
        try:
            control_points = grid.pack_control_point_pairs(on_device=False)
        except:
            print(f'Invalid grid:\n{grid.TargetPoints}\n\n{grid.SourcePoints}')
            raise

        super(GridTransform, self).__init__(control_points)

        self._ForwardInterpolator = None
        self._InverseInterpolator = None
        self._FixedKDTree = None
        self._WarpedKDTree = None
        self._fixedtri = None
        self._grid_targets_stale = False  # the control points were just packed from grid
        pass

    def ToITKString(self):
        numPoints = self.SourcePoints.shape[0]
        (bottom, left, top, right) = self.MappedBoundingBox.ToTuple()
        image_width = (
                right - left)  # We remove one because a 10x10 image is mappped from 0,0 to 10,10, which means the bounding box will be Left=0, Right=10, and width is 11 unless we correct for it.
        image_height = (top - bottom)

        YDim = int(self.grid.grid_dims[0]) - 1  # For whatever reason ITK subtracts one from the dimensions
        XDim = int(self.grid.grid_dims[1]) - 1  # For whatever reason ITK subtracts one from the dimensions

        if self.points.shape[0] != self.grid.grid_dims.prod():
            raise ValueError("Grid transform number of points does not match grid dimensions")

        output = ["GridTransform_double_2_2 vp " + str(numPoints * 2)]
        output.extend(itk_control_point_strings(self.points))

        # ITK expects the image dimensions to be the actual dimensions of the image.  So if an image is 1024 pixels wide
        # then 1024 should be written to the file.
        output.append(f" fp 7 0 {YDim:d} {XDim:d} {left:g} {bottom:g} {_itk_image_size_string(image_width)}"
                      f" {_itk_image_size_string(image_height)}")
        transform_string = ''.join(output)

        return transform_string

    @property
    def WarpedKDTree(self):
        if self._WarpedKDTree is None:
            self._WarpedKDTree = build_nearest_neighbor_index(self.SourcePoints)

        return self._WarpedKDTree

    @property
    def FixedKDTree(self):
        if self._FixedKDTree is None:
            self._FixedKDTree = build_nearest_neighbor_index(self.TargetPoints)

        return self._FixedKDTree

    @property
    def fixedtri(self):
        if self._fixedtri is None:
            self._fixedtri = scipy.spatial.Delaunay(
                nornir_imageregistration.EnsureNumpyArray(self.TargetPoints), incremental=False)

        return self._fixedtri

    @property
    def target_space_trianglulation(self) -> scipy.spatial.Delaunay:
        return self.fixedtri

    def NearestFixedPoint(self, points: NDArray[np.floating]):
        """Return the fixed points nearest to the query points
        :return: Distance, Index
        """
        return self.FixedKDTree.query(points)

    def NearestTargetPoint(self, points: NDArray[np.floating]):
        """Return the target points nearest to the query points
        :return: Distance, Index
        """
        return self.FixedKDTree.query(points)

    def NearestWarpedPoint(self, points: NDArray[np.floating]):
        """Return the fixed points nearest to the query points
        :return: Distance, Index
        """
        return self.WarpedKDTree.query(points)

    def NearestSourcePoint(self, points: NDArray[np.floating]):
        """Return the fixed points nearest to the query points
        :return: Distance, Index
        """
        return self.WarpedKDTree.query(points)

    def Scale(self, scalar):
        """Scale both warped and control space by scalar"""
        self._points *= scalar
        self._grid = self._grid.ScaledSource(scalar)  # forward interpolator and host copies read the lattice
        self.OnTransformChanged()

    def ScaleWarped(self, scalar):
        """Scale source space control points by scalar"""
        self._points[:, 2:4] = self._points[:, 2:4] * scalar
        self._grid = self._grid.ScaledSource(scalar)  # forward interpolator and host copies read the lattice
        self.OnTransformChanged()

    def ScaleFixed(self, scalar):
        """Scale target space control points by scalar"""
        self._points[:, 0:2] = self._points[:, 0:2] * scalar
        self.OnTransformChanged()

    def TranslateFixed(self, offset: NDArray[np.floating]):
        """Translate all fixed points by the specified amount"""

        self._points[:, 0:2] = self._points[:, 0:2] + offset
        self.OnFixedPointChanged()

    def TranslateWarped(self, offset: NDArray[np.floating]):
        """Translate all warped points by the specified amount"""
        self._points[:, 2:4] = self._points[:, 2:4] + offset
        self.OnWarpedPointChanged()

    def GetPointPairsInRect(self, points: NDArray[np.floating],
                            bounds: nornir_imageregistration.Rectangle | NDArray[np.floating]):
        return _grid_point_pairs_in_rect(self._points, points, bounds)

    def GetPointPairsInFixedRect(self, bounds: nornir_imageregistration.Rectangle | NDArray[np.floating]):
        """bounds = [bottom left top right]"""
        return self.GetPointPairsInRect(self.TargetPoints, bounds)

    def GetPointPairsInWarpedRect(self, bounds: nornir_imageregistration.Rectangle | NDArray[np.floating]):
        """bounds = [bottom left top right]"""
        return self.GetPointPairsInRect(self.SourcePoints, bounds)

    def PointPairsToWarpedPoints(self, points: NDArray[np.floating]):
        """Return the warped points from a set of target-source point pairs"""
        return points[:, 2:4]

    def PointPairsToTargetPoints(self, points: NDArray[np.floating]):
        """Return the target points from a set of target-source point pairs"""
        return points[:, 0:2]

    @property
    def ForwardInterpolator(self):
        if self._ForwardInterpolator is None:
            self._ForwardInterpolator = RegularGridInterpolator(self._grid.axis_points,
                                                                np.reshape(self.TargetPoints, (
                                                                    self._grid.grid_dims[0], self._grid.grid_dims[1],
                                                                    2)),
                                                                bounds_error=False)

        return self._ForwardInterpolator

    @property
    def InverseInterpolator(self):
        if self._InverseInterpolator is None:
            self._InverseInterpolator = LinearNDInterpolator(self.fixedtri, self.SourcePoints)

        return self._InverseInterpolator

    def Transform(self, points, **kwargs):
        """Map points from the warped space to fixed space"""
        transPoints = None

        points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
        transPoints = self.ForwardInterpolator(points)
        return transPoints

    def InverseTransform(self, points, **kwargs):
        """Map points from the fixed space to the warped space"""
        transPoints = None

        method = kwargs.get('method', 'linear')

        points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)

        try:
            transPoints = self.InverseInterpolator(points)
        except Exception as e:  # This is usually a scipy.spatial._qhull.QhullError:
            log = logging.getLogger(str(self.__class__))
            log.warning("Could not transform points: " + str(points))
            transPoints = None
            self._InverseInterpolator = None

            # This was added for the case where all points in the triangulation are colinear.
            transPoints = np.empty(points.shape)
            transPoints[:] = np.nan

        return transPoints

    @property
    def FixedTriangles(self):
        return self.fixedtri.simplices

    def GetFixedCentroids(self, triangles=None):
        """Centroids of fixed triangles"""
        if triangles is None:
            triangles = self.FixedTriangles

        fixedTriangleVerticies = self.TargetPoints[triangles]
        swappedTriangleVerticies = np.swapaxes(fixedTriangleVerticies, 0, 2)
        Centroids = np.mean(swappedTriangleVerticies, 1)
        return np.swapaxes(Centroids, 0, 1)

    def RotateTargetPoints(self, rangle: float, rotationCenter: NDArray[np.floating] | None):
        """Rotate all warped points about a center by a given angle"""
        self._points[:, 0:2] = ControlPointBase.RotatePoints(self.TargetPoints, rangle, rotationCenter)
        self.OnTransformChanged()

    def UpdateTargetPointsByIndex(
            self,
            index: int | NDArray[np.integer],
            point: NDArray[np.floating],
            *,
            remove_duplicates: bool = True,
    ) -> int | NDArray[np.integer]:
        """Move target-space control points at *index*.

        *remove_duplicates* is accepted for interface compatibility and is ignored;
        a grid never unique-collapses (source lattice identity).
        """
        xp = cp.get_array_module(self._points)
        point_xp = xp.asarray(point)
        if not isinstance(index, (int, np.integer)):
            index = xp.asarray(index)
        self._points[index, 0:2] = point_xp
        self.OnFixedPointChanged()
        return index

    def UpdateTargetPointsByPosition(
            self,
            old_points: NDArray[np.floating],
            points: NDArray[np.floating],
            *,
            remove_duplicates: bool = True,
    ) -> int | NDArray[np.integer]:
        old_points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(old_points)
        points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
        distance, index = self.NearestFixedPoint(old_points)
        return self.UpdateTargetPointsByIndex(
            cast(int | NDArray[np.integer], index), points, remove_duplicates=remove_duplicates)

    def OnFixedPointChanged(self):
        super(GridTransform, self).OnFixedPointChanged()
        self._grid_targets_stale = True  # interactive edits skip ClearDataStructures
        # Lawson check before OnTransformChanged → ClearDataStructures nulls _fixedtri.
        kept_tri = _fixedtri_kept_across_clear(self)
        # Interactive-edit OnTransformChanged skips ClearDataStructures; still drop
        # interpolators so the next query rebinds to relocated vertices / new values.
        self._ForwardInterpolator = None
        self._InverseInterpolator = None
        self._FixedKDTree = None
        try:
            from nornir_imageregistration import interactive_edit
            if interactive_edit.in_progress():
                super(ControlPointBase, self).OnTransformChanged()
            else:
                super(GridTransform, self).OnTransformChanged()
        except ImportError:
            super(GridTransform, self).OnTransformChanged()
        if kept_tri is not None:
            self._fixedtri = kept_tri
        else:
            _rebuild_fixedtri_scipy(self)

    def OnWarpedPointChanged(self):
        raise NotImplementedError("Grid transforms have a fixed grid of points, they should not change")

    def ClearDataStructures(self):
        """Something about the transform has changed, for example the points.
           Clear out our data structures so we do not use bad data"""
        super(GridTransform, self).ClearDataStructures()
        self._fixedtri = None
        self._FixedKDTree = None
        self._WarpedKDTree = None  # Scale and ScaleWarped move the source lattice
        self._grid_targets_stale = True
        self._ForwardInterpolator = None
        self._InverseInterpolator = None


class GridTransform_GPUComponent(ITransformScaling, ITransformRelativeScaling, ITransformTranslation,
                                 ITransformTargetRotation, ITargetSpaceControlPointEdit,
                                 IGridTransform, ITriangulatedTargetSpace, ControlPointBase_GPUComponent):
    # True after anything may have moved the target points; the grid property then brings the grid's copy in step.
    _grid_targets_stale: bool = True

    @property
    def type(self) -> TransformType:
        return TransformType.GRID

    @property
    def grid(self) -> ITKGridDivision:
        """The source lattice, holding this transform's current target points."""
        if self._grid_targets_stale:
            self._grid = _grid_on_current_targets(self._grid, self.TargetPoints)
            self._grid_targets_stale = False
        return self._grid

    @property
    def grid_dims(self) -> tuple[int, int]:
        rows, cols = self._grid.grid_dims
        return int(rows), int(cols)

    def Load(self, TransformString: str, pixelSpacing=None):
        """
        Creates an instance of the transform from the TransformString
        """
        return nornir_imageregistration.transforms.factory.LoadTransform(TransformString, pixelSpacing)

    def __getstate__(self):
        odict = {'_points': self._points,
                 '_grid': self._grid}

        return odict

    def __setstate__(self, dictionary):
        self.__dict__.update(dictionary)  # type: ignore[attr-defined]
        self.OnChangeEventListeners = []
        self._ForwardInterpolator = None
        self._InverseInterpolator = None
        self._FixedKDTree = None
        self._WarpedKDTree = None
        self._fixedtri = None
        self.OnTransformChanged()

    def __init__(self,
                 grid: ITKGridDivision):

        self._grid = grid
        try:
            control_points = grid.pack_control_point_pairs(on_device=True)
        except:
            print(f'Invalid grid:\n{grid.TargetPoints}\n\n{grid.SourcePoints}')
            raise

        super(GridTransform_GPUComponent, self).__init__(control_points)

        self._ForwardInterpolator = None
        self._InverseInterpolator = None
        self._FixedKDTree = None
        self._WarpedKDTree = None
        self._fixedtri = None
        self._scipy_forward_grid = False
        self._scipy_inverse_interp = False
        self._grid_targets_stale = False  # the control points were just packed from grid
        pass

    def ToITKString(self):
        numPoints = self.SourcePoints.shape[0]
        (bottom, left, top, right) = self.MappedBoundingBox.ToTuple()
        image_width = (
                right - left)  # We remove one because a 10x10 image is mappped from 0,0 to 10,10, which means the bounding box will be Left=0, Right=10, and width is 11 unless we correct for it.
        image_height = (top - bottom)

        YDim = int(self.grid.grid_dims[0]) - 1  # For whatever reason ITK subtracts one from the dimensions
        XDim = int(self.grid.grid_dims[1]) - 1  # For whatever reason ITK subtracts one from the dimensions

        output = ["GridTransform_double_2_2 vp " + str(numPoints * 2)]
        output.extend(itk_control_point_strings(self.points))

        # ITK expects the image dimensions to be the actual dimensions of the image.  So if an image is 1024 pixels wide
        # then 1024 should be written to the file.
        output.append(f" fp 7 0 {YDim:d} {XDim:d} {left:g} {bottom:g} {_itk_image_size_string(image_width)}"
                      f" {_itk_image_size_string(image_height)}")
        transform_string = ''.join(output)

        return transform_string

    @property
    def WarpedKDTree(self):
        if self._WarpedKDTree is None:
            self._WarpedKDTree = build_nearest_neighbor_index(self.SourcePoints)

        return self._WarpedKDTree

    @property
    def FixedKDTree(self):
        if self._FixedKDTree is None:
            self._FixedKDTree = build_nearest_neighbor_index(self.TargetPoints)

        return self._FixedKDTree

    @property
    def fixedtri(self):
        if self._fixedtri is None:
            self._fixedtri = scipy.spatial.Delaunay(
                nornir_imageregistration.EnsureNumpyArray(self.TargetPoints), incremental=False)

        return self._fixedtri

    @property
    def target_space_trianglulation(self) -> scipy.spatial.Delaunay:
        return self.fixedtri

    def NearestFixedPoint(self, points: NDArray[np.floating]):
        """Return the fixed points nearest to the query points
        :return: Distance, Index
        """
        return self.FixedKDTree.query(points)

    def NearestTargetPoint(self, points: NDArray[np.floating]):
        """Return the target points nearest to the query points
        :return: Distance, Index
        """
        return self.FixedKDTree.query(points)

    def NearestWarpedPoint(self, points: NDArray[np.floating]):
        """Return the fixed points nearest to the query points
        :return: Distance, Index
        """
        return self.WarpedKDTree.query(points)

    def NearestSourcePoint(self, points: NDArray[np.floating]):
        """Return the fixed points nearest to the query points
        :return: Distance, Index
        """
        return self.WarpedKDTree.query(points)

    def Scale(self, scalar):
        """Scale both warped and control space by scalar"""
        self._points *= scalar
        self._grid = self._grid.ScaledSource(scalar)  # forward interpolator and host copies read the lattice
        self.OnTransformChanged()

    def ScaleWarped(self, scalar):
        """Scale source space control points by scalar"""
        self._points[:, 2:4] = self._points[:, 2:4] * scalar
        self._grid = self._grid.ScaledSource(scalar)  # forward interpolator and host copies read the lattice
        self.OnTransformChanged()

    def ScaleFixed(self, scalar):
        """Scale target space control points by scalar"""
        self._points[:, 0:2] = self._points[:, 0:2] * scalar
        self.OnTransformChanged()

    def TranslateFixed(self, offset: NDArray[np.floating]):
        """Translate all fixed points by the specified amount"""

        self._points[:, 0:2] = self._points[:, 0:2] + cp.asarray(offset)
        self.OnFixedPointChanged()

    def TranslateWarped(self, offset: NDArray[np.floating]):
        """Translate all warped points by the specified amount"""
        self._points[:, 2:4] = self._points[:, 2:4] + cp.asarray(offset)
        self.OnWarpedPointChanged()

    def GetPointPairsInRect(self, points: NDArray[np.floating],
                            bounds: nornir_imageregistration.Rectangle | NDArray[np.floating]):
        return _grid_point_pairs_in_rect(self._points, points, bounds)

    def GetPointPairsInFixedRect(self, bounds: nornir_imageregistration.Rectangle | NDArray[np.floating]):
        """bounds = [bottom left top right]"""
        return self.GetPointPairsInRect(self.TargetPoints, bounds)

    def GetPointPairsInWarpedRect(self, bounds: nornir_imageregistration.Rectangle | NDArray[np.floating]):
        """bounds = [bottom left top right]"""
        return self.GetPointPairsInRect(self.SourcePoints, bounds)

    def PointPairsToWarpedPoints(self, points: NDArray[np.floating]):
        """Return the warped points from a set of target-source point pairs"""
        return points[:, 2:4]

    def PointPairsToTargetPoints(self, points: NDArray[np.floating]):
        """Return the target points from a set of target-source point pairs"""
        return points[:, 0:2]

    @property
    def ForwardInterpolator(self):
        if self._ForwardInterpolator is None:
            if cuRegularGridInterpolator is not None:
                # axis_points is a list of 1d axis samples (different lengths); never cp.array() the whole list.
                axes = tuple(cp.asarray(x, dtype=np.float64) for x in self._grid.axis_points)
                vals = cp.reshape(
                    cp.asarray(self.TargetPoints, dtype=np.float64),
                    (int(self._grid.grid_dims[0]), int(self._grid.grid_dims[1]), 2),
                )
                self._ForwardInterpolator = cuRegularGridInterpolator(
                    axes,
                    vals,
                    bounds_error=False,
                )
                self._scipy_forward_grid = False
            else:
                axes = tuple(np.asarray(x) for x in self._grid.axis_points)
                vals = np.reshape(
                    nornir_imageregistration.EnsureNumpyArray(self.TargetPoints),
                    (int(self._grid.grid_dims[0]), int(self._grid.grid_dims[1]), 2),
                )
                self._ForwardInterpolator = RegularGridInterpolator(axes, vals, bounds_error=False)
                self._scipy_forward_grid = True

        return self._ForwardInterpolator

    @property
    def InverseInterpolator(self):
        if self._InverseInterpolator is None:
            # Topology-preserving path: reuse cached simplices with live TargetPoints
            # (no Qhull / cupyx Delaunay). Used after Spacebar / point edits when the
            # Lawson certificate kept ``_fixedtri``.
            if self._fixedtri is not None:
                self._InverseInterpolator = _linear_nd_from_fixed_simplices(
                    nornir_imageregistration.EnsureNumpyArray(self.TargetPoints),
                    nornir_imageregistration.EnsureNumpyArray(self.SourcePoints),
                    self._fixedtri.simplices,
                )
                self._scipy_inverse_interp = True
                return self._InverseInterpolator

            force_scipy = (
                    nornir_imageregistration.GetActiveComputationLib()
                    == nornir_imageregistration.ComputationLib.cupy
                    and _assemble_inverse_use_scipy())
            interp, uses_scipy = _build_linear_nd_interpolator(
                self.TargetPoints,
                self.SourcePoints,
                force_scipy=force_scipy,
            )
            self._InverseInterpolator = interp
            self._scipy_inverse_interp = uses_scipy
            _cache_fixedtri_from_inverse(self, interp, uses_scipy)

        return self._InverseInterpolator

    def Transform(self, points, **kwargs):
        """Map points from the warped space to fixed space"""
        points = nornir_imageregistration.EnsurePointsAre2DCuPyArray(points)
        interp = self.ForwardInterpolator
        if self._scipy_forward_grid:
            pn = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
            return cp.asarray(interp(pn))
        return interp(points)

    def InverseTransform(self, points, **kwargs):
        """Map points from the fixed space to the warped space"""
        if getattr(self, '_scipy_inverse_interp', False):
            points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
        elif self._InverseInterpolator is None:
            _ = self.InverseInterpolator
            if getattr(self, '_scipy_inverse_interp', False):
                points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
            else:
                points = nornir_imageregistration.EnsurePointsAre2DCuPyArray(points)
        else:
            points = nornir_imageregistration.EnsurePointsAre2DCuPyArray(points)
        return _inverse_transform_with_linear_nd_fallback(
            self,
            points,
            scipy_flag_attr='_scipy_inverse_interp',
            interpolator_property='InverseInterpolator',
            # Integer pixel queries (assembly's GetROICoords) get float64, as from SciPy: casting to the query dtype
            # truncated source coordinates to whole pixels and made NaN (outside the grid) INT_MIN, a finite value.
            output_dtype=points.dtype if points.dtype.kind == 'f' else np.float64,
        )

    @property
    def FixedTriangles(self):
        return self.fixedtri.simplices

    def GetFixedCentroids(self, triangles=None):
        """Centroids of fixed triangles"""
        if triangles is None:
            triangles = self.FixedTriangles

        fixedTriangleVerticies = self.TargetPoints[triangles]
        xp = cp.get_array_module(fixedTriangleVerticies)
        swappedTriangleVerticies = xp.swapaxes(fixedTriangleVerticies, 0, 2)
        Centroids = xp.mean(swappedTriangleVerticies, 1)
        return xp.swapaxes(Centroids, 0, 1)

    def RotateTargetPoints(self, rangle: float, rotationCenter: NDArray[np.floating] | None):
        """Rotate all warped points about a center by a given angle"""
        xp = cp.get_array_module(self.TargetPoints)
        center = rotationCenter if rotationCenter is not None else xp.mean(self.TargetPoints, axis=0)
        self._points[:, 0:2] = ControlPointBase_GPUComponent.RotatePoints(self.TargetPoints, rangle, center)
        self.OnTransformChanged()

    def UpdateTargetPointsByIndex(
            self,
            index: int | NDArray[np.integer],
            point: NDArray[np.floating],
            *,
            remove_duplicates: bool = True,
    ) -> int | NDArray[np.integer]:
        """Move target-space control points at *index*.

        *remove_duplicates* is accepted for interface compatibility and is ignored;
        a grid never unique-collapses (source lattice identity).
        """
        xp = cp.get_array_module(self._points)
        point_xp = xp.asarray(point)
        if not isinstance(index, (int, np.integer)):
            index = xp.asarray(index)
        self._points[index, 0:2] = point_xp
        self.OnFixedPointChanged()
        return index

    def UpdateTargetPointsByPosition(
            self,
            old_points: NDArray[np.floating],
            points: NDArray[np.floating],
            *,
            remove_duplicates: bool = True,
    ) -> int | NDArray[np.integer]:
        old_points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(old_points)
        points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
        distance, index = self.NearestFixedPoint(old_points)
        return self.UpdateTargetPointsByIndex(
            cast(int | NDArray[np.integer], index), points, remove_duplicates=remove_duplicates)

    def OnFixedPointChanged(self):
        super(GridTransform_GPUComponent, self).OnFixedPointChanged()
        self._grid_targets_stale = True  # interactive edits skip ClearDataStructures
        # Lawson check before OnTransformChanged → ClearDataStructures nulls _fixedtri.
        kept_tri = _fixedtri_kept_across_clear(self)
        self._ForwardInterpolator = None
        self._InverseInterpolator = None
        self._FixedKDTree = None
        try:
            from nornir_imageregistration import interactive_edit
            if interactive_edit.in_progress():
                super(ControlPointBase_GPUComponent, self).OnTransformChanged()
            else:
                super(GridTransform_GPUComponent, self).OnTransformChanged()
        except ImportError:
            super(GridTransform_GPUComponent, self).OnTransformChanged()
        if kept_tri is not None:
            self._fixedtri = kept_tri
        else:
            _rebuild_fixedtri_scipy(self)

    def OnWarpedPointChanged(self):
        raise NotImplementedError("Grid transforms have a fixed grid of points, they should not change")

    def ClearDataStructures(self):
        """Something about the transform has changed, for example the points.
           Clear out our data structures so we do not use bad data"""
        super(GridTransform_GPUComponent, self).ClearDataStructures()
        self._fixedtri = None
        self._FixedKDTree = None
        self._WarpedKDTree = None  # Scale and ScaleWarped move the source lattice
        self._grid_targets_stale = True
        self._ForwardInterpolator = None
        self._InverseInterpolator = None


class GridTransform_GPU(ITransformScaling, ITransformRelativeScaling, ITransformTranslation,
                        ITransformTargetRotation, ITargetSpaceControlPointEdit,
                        IGridTransform, ControlPointBase_GPUComponent):
    # True after anything may have moved the target points; the grid property then brings the grid's copy in step.
    _grid_targets_stale: bool = True

    @property
    def type(self) -> TransformType:
        return TransformType.GRID

    @property
    def grid(self) -> ITKGridDivision:
        """The source lattice, holding this transform's current target points."""
        if self._grid_targets_stale:
            self._grid = _grid_on_current_targets(self._grid, self.TargetPoints)
            self._grid_targets_stale = False
        return self._grid

    @property
    def grid_dims(self) -> tuple[int, int]:
        rows, cols = self._grid.grid_dims
        return int(rows), int(cols)

    def Load(self, TransformString: str, pixelSpacing=None):
        """
        Creates an instance of the transform from the TransformString
        """
        return nornir_imageregistration.transforms.factory.LoadTransform(TransformString, pixelSpacing)

    def __getstate__(self):
        odict = {'_points': self._points,
                 '_grid': self._grid}

        return odict

    def __setstate__(self, dictionary):
        self.__dict__.update(dictionary)  # type: ignore[attr-defined]
        self.OnChangeEventListeners = []
        self._ForwardInterpolator = None
        self._InverseInterpolator = None
        self._FixedKDTree = None
        self._WarpedKDTree = None
        self._fixedtri = None
        self.OnTransformChanged()

    def __init__(self,
                 grid: ITKGridDivision):

        self._grid = grid
        try:
            control_points = grid.pack_control_point_pairs(on_device=True)
        except:
            print(f'Invalid grid:\n{grid.TargetPoints}\n\n{grid.SourcePoints}')
            raise

        super(GridTransform_GPU, self).__init__(control_points)

        self._ForwardInterpolator = None
        self._InverseInterpolator = None
        self._scipy_forward_grid = False
        self._scipy_inverse_interp = False
        self._grid_targets_stale = False  # the control points were just packed from grid
        pass

    def ToITKString(self):
        numPoints = self.SourcePoints.shape[0]
        bottom, left, top, right = cast(tuple[float, float, float, float], self.MappedBoundingBox.ToTuple())
        image_width = (
                right - left)  # We remove one because a 10x10 image is mappped from 0,0 to 10,10, which means the bounding box will be Left=0, Right=10, and width is 11 unless we correct for it.
        image_height = (top - bottom)

        YDim = int(self.grid.grid_dims[0]) - 1  # For whatever reason ITK subtracts one from the dimensions
        XDim = int(self.grid.grid_dims[1]) - 1  # For whatever reason ITK subtracts one from the dimensions

        output = ["GridTransform_double_2_2 vp " + str(numPoints * 2)]
        output.extend(itk_control_point_strings(self.points))

        # ITK expects the image dimensions to be the actual dimensions of the image.  So if an image is 1024 pixels wide
        # then 1024 should be written to the file.
        output.append(f" fp 7 0 {YDim:d} {XDim:d} {left:g} {bottom:g} {_itk_image_size_string(image_width)}"
                      f" {_itk_image_size_string(image_height)}")
        transform_string = ''.join(output)

        return transform_string

    def NearestFixedPoint(self, points: NDArray[np.floating]):
        """Return the fixed points nearest to the query points
        :return: Distance, Index
        """
        return None

    def NearestWarpedPoint(self, points: NDArray[np.floating]):
        """Return the fixed points nearest to the query points
        :return: Distance, Index
        """
        return None

    def Scale(self, scalar):
        """Scale both warped and control space by scalar"""
        self._points *= scalar
        self._grid = self._grid.ScaledSource(scalar)  # forward interpolator and host copies read the lattice
        self.OnTransformChanged()

    def ScaleWarped(self, scalar):
        """Scale source space control points by scalar"""
        self._points[:, 2:4] = self._points[:, 2:4] * scalar
        self._grid = self._grid.ScaledSource(scalar)  # forward interpolator and host copies read the lattice
        self.OnTransformChanged()

    def ScaleFixed(self, scalar):
        """Scale target space control points by scalar"""
        self._points[:, 0:2] = self._points[:, 0:2] * scalar
        self.OnTransformChanged()

    def TranslateFixed(self, offset: NDArray[np.floating]):
        """Translate all fixed points by the specified amount"""

        self._points[:, 0:2] = self._points[:, 0:2] + cp.asarray(offset)
        self.OnFixedPointChanged()

    def TranslateWarped(self, offset: NDArray[np.floating]):
        """Translate all warped points by the specified amount"""
        self._points[:, 2:4] = self._points[:, 2:4] + cp.asarray(offset)
        self.OnWarpedPointChanged()

    def GetPointPairsInRect(self, points: NDArray[np.floating],
                            bounds: nornir_imageregistration.Rectangle | NDArray[np.floating]):
        return _grid_point_pairs_in_rect(self._points, points, bounds)

    def GetPointPairsInFixedRect(self, bounds: nornir_imageregistration.Rectangle | NDArray[np.floating]):
        """bounds = [bottom left top right]"""
        return self.GetPointPairsInRect(self.TargetPoints, bounds)

    def GetPointPairsInWarpedRect(self, bounds: nornir_imageregistration.Rectangle | NDArray[np.floating]):
        """bounds = [bottom left top right]"""
        return self.GetPointPairsInRect(self.SourcePoints, bounds)

    def PointPairsToWarpedPoints(self, points: NDArray[np.floating]):
        """Return the warped points from a set of target-source point pairs"""
        return points[:, 2:4]

    def PointPairsToTargetPoints(self, points: NDArray[np.floating]):
        """Return the target points from a set of target-source point pairs"""
        return points[:, 0:2]

    @property
    def ForwardInterpolator(self):
        if self._ForwardInterpolator is None:
            if cuRegularGridInterpolator is not None:
                axes = tuple(cp.asarray(x, dtype=np.float64) for x in self._grid.axis_points)
                vals = cp.reshape(
                    cp.asarray(self.TargetPoints, dtype=np.float64),
                    (int(self._grid.grid_dims[0]), int(self._grid.grid_dims[1]), 2),
                )
                self._ForwardInterpolator = cuRegularGridInterpolator(
                    axes,
                    vals,
                    bounds_error=False,
                )
                self._scipy_forward_grid = False
            else:
                axes = tuple(np.asarray(x) for x in self._grid.axis_points)
                vals = np.reshape(
                    nornir_imageregistration.EnsureNumpyArray(self.TargetPoints),
                    (int(self._grid.grid_dims[0]), int(self._grid.grid_dims[1]), 2),
                )
                self._ForwardInterpolator = RegularGridInterpolator(axes, vals, bounds_error=False)
                self._scipy_forward_grid = True

        return self._ForwardInterpolator

    @property
    def InverseInterpolator(self):
        if self._InverseInterpolator is None:
            if cuRBFInterpolator is not None:
                self._InverseInterpolator = cuRBFInterpolator(self.TargetPoints, self.SourcePoints)
                self._scipy_inverse_interp = False
            else:
                tgt = nornir_imageregistration.EnsureNumpyArray(self.TargetPoints)
                src = nornir_imageregistration.EnsureNumpyArray(self.SourcePoints)
                if SciPyRBFInterpolator is not None:
                    try:
                        self._InverseInterpolator = SciPyRBFInterpolator(tgt, src)
                    except Exception:
                        tri = scipy.spatial.Delaunay(tgt)
                        self._InverseInterpolator = LinearNDInterpolator(tri, src)
                else:
                    tri = scipy.spatial.Delaunay(tgt)
                    self._InverseInterpolator = LinearNDInterpolator(tri, src)
                self._scipy_inverse_interp = True

        return self._InverseInterpolator

    def Transform(self, points, **kwargs):
        """Map points from the warped space to fixed space"""
        points = nornir_imageregistration.EnsurePointsAre2DCuPyArray(points)
        interp = self.ForwardInterpolator
        if self._scipy_forward_grid:
            pn = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
            return cp.asarray(interp(pn))
        return interp(points)

    def InverseTransform(self, points, **kwargs):
        """Map points from the fixed space to the warped space"""
        points = nornir_imageregistration.EnsurePointsAre2DCuPyArray(points)
        interp = self.InverseInterpolator
        if self._scipy_inverse_interp:
            pn = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
            return cp.asarray(interp(pn))
        return interp(points)

    def RotateTargetPoints(self, rangle: float, rotationCenter: NDArray[np.floating] | None):
        """Rotate all warped points about a center by a given angle"""
        xp = cp.get_array_module(self.TargetPoints)
        center = rotationCenter if rotationCenter is not None else xp.mean(self.TargetPoints, axis=0)
        self._points[:, 0:2] = ControlPointBase_GPUComponent.RotatePoints(self.TargetPoints, rangle, center)
        self.OnTransformChanged()

    def UpdateTargetPointsByIndex(
            self,
            index: int | NDArray[np.integer],
            point: NDArray[np.floating],
            *,
            remove_duplicates: bool = True,
    ) -> int | NDArray[np.integer]:
        """Move target-space control points at *index*.

        *remove_duplicates* is accepted for interface compatibility and is ignored;
        a grid never unique-collapses (source lattice identity).
        """
        xp = cp.get_array_module(self._points)
        point_xp = xp.asarray(point)
        if not isinstance(index, (int, np.integer)):
            index = xp.asarray(index)
        self._points[index, 0:2] = point_xp
        self.OnFixedPointChanged()
        return index

    def UpdateTargetPointsByPosition(
            self,
            old_points: NDArray[np.floating],
            points: NDArray[np.floating],
            *,
            remove_duplicates: bool = True,
    ) -> int | NDArray[np.integer]:
        old_points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(old_points)
        points = nornir_imageregistration.EnsurePointsAre2DNumpyArray(points)
        query_result = cast(
            tuple[float | NDArray[np.floating], int | NDArray[np.integer]],
            self.NearestFixedPoint(old_points),
        )
        distance, index = query_result
        return self.UpdateTargetPointsByIndex(
            cast(int | NDArray[np.integer], index), points, remove_duplicates=remove_duplicates)

    def OnFixedPointChanged(self):
        super(GridTransform_GPU, self).OnFixedPointChanged()
        self._grid_targets_stale = True  # interactive edits skip ClearDataStructures
        try:
            from nornir_imageregistration import interactive_edit
            if interactive_edit.in_progress():
                self._ForwardInterpolator = None
                self._InverseInterpolator = None
                super(ControlPointBase_GPUComponent, self).OnTransformChanged()
                return
        except ImportError:
            pass
        self._ForwardInterpolator = None
        self._InverseInterpolator = None
        super(GridTransform_GPU, self).OnTransformChanged()

    def OnWarpedPointChanged(self):
        raise NotImplementedError("Grid transforms have a fixed grid of points, they should not change")

    def ClearDataStructures(self):
        """Something about the transform has changed, for example the points.
           Clear out our data structures so we do not use bad data"""
        super(GridTransform_GPU, self).ClearDataStructures()
        self._ForwardInterpolator = None
        self._InverseInterpolator = None
        self._grid_targets_stale = True
