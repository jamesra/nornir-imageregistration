"""
Within-tile shading (camera / beam pattern) of a section, measured from the tiles the gain solve already reads.

Some sections show a brightness pattern that repeats inside every tile (a beam that is not centred, vignetting); the
per-tile gains do not remove it. Design: ``.cursor/plans/tile_shading_correction.plan.md``; method settled by James in
review question q001335 ("clipped-deg2", 2026-12-09):

1. While the gain solve has each tile in hand, it is reduced at once to a small block-mean image
   (:data:`REDUCED_LONG_SIDE` pixels on its long side), with no-data pixels left out of each block mean and a valid
   count kept per block. The reductions of a section stay in memory (:class:`ShadeAccumulator`); the tiles do not.
2. After the solve, each reduction is divided by its tile's gain. Pass 1: the mean and population sigma at each
   reduced pixel over the tiles. Pass 2: the **clipped mean**, counting a tile only within mean +- ``CLIP_SIGMAS``
   sigma at that pixel (single tiles' debris, knife lines and holes are rejected).
3. A **degree-2 2D polynomial** (all x^i y^j, i + j <= 2, x and y in [-1, 1] over the tile) is fitted by least squares
   to the clipped mean block-averaged on a ``FIT_GRID`` x ``FIT_GRID`` grid. The shade field is that surface divided
   by its mean: :attr:`ShadeField.coefficients`, in :data:`TERMS` order.
4. The check is the surface's range (max - min) in crush quanta (the section's level-1 step,
   ``noise_crush.shading_quantum``); a section above :data:`FLAG_RANGE_QUANTA` is flagged (RC3-v2: clean sections
   0.6-1.0 q, camera-artifact sections 3.8-5.6 q, q001335). Below :data:`MIN_TILES` tiles the mean is tissue, not
   shading, and nothing is measured.

Why reductions and not the tiles: the field is a smooth degree-2 surface fitted on a 64 x 64 grid, so per-pixel
clipping at the tile's own resolution buys nothing (validated against RC3's per-pixel method at downsample 4 on a
synthetic ramp-plus-debris section: the ratios agree within 0.002). A 256-pixel reduction is about 0.25 MB a tile in
float32 plus its counts (about 330 MB for an 853-tile section); a section that would need more than
:data:`MAX_REDUCTION_BYTES` is reduced further instead of spilling to disk.

Coordinates: row 0 of a tile array is its top (y = -1), column 0 its left (x = -1); pixel centres sit at
``(index + 0.5) / size * 2 - 1``. Host-only: NumPy.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import threading
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: Version of the method below; part of every recorded field, so a changed method can be told apart.
FIELD_VERSION = 1
#: Long side, in pixels, of each tile's block-mean reduction (a 4096-pixel tile: 16 x 16 pixel blocks).
REDUCED_LONG_SIDE = 256
#: Largest memory for a section's reductions (block means float32 + valid counts); larger sections reduce further.
MAX_REDUCTION_BYTES = 1 << 30
#: Smallest long side a section is reduced to under the memory bound.
MIN_REDUCED_LONG_SIDE = 64
#: A tile's reduced pixel counts only within mean +- this many sigma at that pixel (q001335).
CLIP_SIGMAS = 2.5
#: The clipped mean is block-averaged to this many cells per axis before the fit (q001335).
FIT_GRID = 64
#: Polynomial terms of the surface, as (power of x, power of y): all i + j <= 2.
TERMS: tuple[tuple[int, int], ...] = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
#: Fewer tiles than this: the per-pixel mean is tissue, not shading (plan, "Check and flag").
MIN_TILES = 50
#: A surface whose range exceeds this many crush quanta is flagged (q001335: "about 2 q"). The quantum is the section's
#: level-1 step (``noise_crush.shading_quantum``), the unit RC3's round-3 measurements were made in.
FLAG_RANGE_QUANTA = 2.0
#: Pixels per axis of the grid the surface is evaluated on for its range and box ratios (RC3 used 1024: level 4).
EVAL_SIZE = 1024
#: Side of the boxes, as a fraction of the tile, whose surface means are compared with the centre box (RC3: 5%).
BOX_FRACTION = 0.05
#: Boxes compared with the centre: name -> (row, column) with 0 = top / left, 1 = middle, 2 = bottom / right.
BOXES: dict[str, tuple[int, int]] = {
    'top_left': (0, 0), 'top': (0, 1), 'top_right': (0, 2),
    'left': (1, 0), 'right': (1, 2),
    'bottom_left': (2, 0), 'bottom': (2, 1), 'bottom_right': (2, 2)}


def _edges(size: int, cells: int) -> NDArray:
    """Start index of each of ``cells`` near-equal blocks over ``size`` pixels."""
    return np.floor(np.arange(cells) * (size / cells)).astype(np.intp)


def reduced_shape(height: int, width: int, tiles: int, long_side: int = REDUCED_LONG_SIDE,
                  max_bytes: int = MAX_REDUCTION_BYTES) -> tuple[int, int]:
    """
    Shape of a tile's reduction: ``long_side`` on its long side (never larger than the tile), shrunk until ``tiles``
    reductions (float32 means and uint16 counts) fit in ``max_bytes``.
    """
    side = min(int(long_side), max(height, width))
    shape = _shape_for(height, width, side)
    while side > MIN_REDUCED_LONG_SIDE and tiles * shape[0] * shape[1] * 6 > max_bytes:
        side = max(MIN_REDUCED_LONG_SIDE, side * 3 // 4)
        shape = _shape_for(height, width, side)
    return shape


def _shape_for(height: int, width: int, side: int) -> tuple[int, int]:
    scale = side / max(height, width)
    return max(1, min(height, round(height * scale))), max(1, min(width, round(width * scale)))


def block_reduce(values: NDArray, valid: NDArray, shape: tuple[int, int]) -> tuple[NDArray, NDArray]:
    """
    Mean of the valid pixels of each block of ``values`` reduced to ``shape``, and the number of valid pixels per block.

    ``values`` must hold 0 at invalid pixels (``valid`` False): they are summed as they are, to avoid a masked copy of
    a full-resolution tile in the reader threads. Sums are accumulated in float64; the means are float32 (NaN where a
    block has no valid pixel). A tile that divides evenly into ``shape`` is reduced by a reshape (a 4096-pixel tile to
    256: about 30 ms); any other with ``reduceat`` (about ten times slower; such tiles are small: cropped imports).
    """
    values = np.asarray(values)
    valid = np.asarray(valid, dtype=bool)
    (h, w), (rh, rw) = values.shape, shape
    if h % rh == 0 and w % rw == 0:
        sums = values.reshape(rh, h // rh, rw, w // rw).sum(axis=(1, 3), dtype=np.float64)
        counts = valid.reshape(rh, h // rh, rw, w // rw).sum(axis=(1, 3), dtype=np.int32)
    else:
        rows, cols = _edges(h, rh), _edges(w, rw)
        sums = np.add.reduceat(np.add.reduceat(values, rows, axis=0, dtype=np.float64), cols, axis=1)
        counts = np.add.reduceat(np.add.reduceat(valid, rows, axis=0, dtype=np.int32), cols, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan).astype(np.float32)
    return means, counts


@dataclasses.dataclass(frozen=True)
class ShadeField:
    """A section's fitted shading surface and what the check needs from it."""
    #: Surface divided by its mean over the tile, in :data:`TERMS` order (x, y in [-1, 1]).
    coefficients: tuple[float, ...]
    #: Mean of the fitted surface over the tile, counts (gain-corrected).
    level: float
    #: max - min of the fitted surface over the tile, counts.
    range_counts: float
    #: Tiles that contributed to the clipped mean.
    tiles: int
    #: Fraction of valid reduced tile pixels rejected by the clip.
    rejected_fraction: float
    #: Mean of the surface in each of :data:`BOXES` divided by the centre box's.
    ratios: dict[str, float]
    #: Shape of each tile's reduction (rows, columns) the field was measured on.
    reduced_shape: tuple[int, int]
    version: int = FIELD_VERSION

    def range_quanta(self, quantum: float) -> float:
        """The surface's range in crush quanta of ``quantum`` counts (``noise_crush.shading_quantum``)."""
        return self.range_counts / float(quantum)

    def flagged(self, quantum: float) -> bool:
        """Whether the range exceeds :data:`FLAG_RANGE_QUANTA` quanta of ``quantum`` counts."""
        return self.range_quanta(quantum) > FLAG_RANGE_QUANTA

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form (the import gains cache keeps it, so a restart reads no tile)."""
        out = dataclasses.asdict(self)
        out['coefficients'] = list(self.coefficients)
        out['reduced_shape'] = list(self.reduced_shape)
        return out

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> ShadeField:
        """Inverse of :meth:`to_dict`."""
        return cls(coefficients=tuple(float(c) for c in values['coefficients']), level=float(values['level']),
                   range_counts=float(values['range_counts']), tiles=int(values['tiles']),
                   rejected_fraction=float(values['rejected_fraction']),
                   ratios={str(k): float(v) for k, v in values['ratios'].items()},
                   reduced_shape=(int(values['reduced_shape'][0]), int(values['reduced_shape'][1])),
                   version=int(values.get('version', FIELD_VERSION)))

    def coefficients_text(self) -> str:
        """The normalized coefficients as recorded on a filter (comma-separated, :data:`TERMS` order)."""
        return format_coefficients(self.coefficients)

    def describe(self, quantum: float | None) -> str:
        """One log line: tiles, range (in quanta when ``quantum`` is known), the box ratios and the clip."""
        if quantum:
            size = f"range {self.range_quanta(quantum):.2f} q (q = {quantum:.1f} counts), " \
                   f"flagged {'yes' if self.flagged(quantum) else 'no'}"
        else:
            size = f"range {100.0 * self.range_counts / self.level:.2f}% of the mean (no crush quantum: not flagged)"
        ratios = ', '.join(f"{name} {value:.3f}" for name, value in self.ratios.items())
        return (f"{self.tiles} tiles, {size}; vs centre: {ratios}; "
                f"{100.0 * self.rejected_fraction:.2f}% clipped")


def format_coefficients(coefficients: Iterable[float]) -> str:
    """Comma-separated coefficients rounded to 1e-6 (relative to a mean of 1: far below a crush quantum)."""
    return ','.join(f"{float(c):.6f}" for c in coefficients)


def parse_coefficients(text: str) -> tuple[float, ...]:
    """Inverse of :func:`format_coefficients`."""
    return tuple(float(v) for v in text.split(','))


def coefficients_checksum(text: str, tiles: int) -> str:
    """Digest of a recorded field (its coefficient text and tile count), for staleness checks like TileGainsChecksum."""
    return hashlib.md5(f"v{FIELD_VERSION};{tiles};{text}".encode('ascii')).hexdigest()


def _axis(size: int) -> NDArray:
    """Normalized pixel-centre coordinates of ``size`` pixels over [-1, 1]."""
    return (np.arange(size) + 0.5) / size * 2.0 - 1.0


def evaluate(coefficients: Iterable[float], height: int, width: int) -> NDArray:
    """The surface on a ``height`` x ``width`` pixel grid (float64). Normalized coefficients give the shade field."""
    c = list(coefficients)
    y = _axis(height)[:, None]
    x = _axis(width)[None, :]
    out = np.zeros((height, width), dtype=np.float64)
    for (i, j), coefficient in zip(TERMS, c):
        out += coefficient * (x ** i) * (y ** j)
    return out


@functools.lru_cache(maxsize=4)
def inverse_field(coefficients: tuple[float, ...], height: int, width: int) -> NDArray:
    """
    ``1 / field`` of normalized coefficients on a ``height`` x ``width`` tile (float32, read-only), the factor a
    reader divides a tile by (phase 2: ``noise_crush.apply_unit_shading``).

    Cached: every tile of a level has one shape, so the surface is evaluated once per level, not once per tile (a
    level-1 tile of 4096 x 4096 costs about 0.3 s to evaluate and 64 MB; at most four are kept). A field that is not
    positive everywhere is not a shade field (a recorded one is within a few percent of 1): ValueError, rather than an
    assembled image divided by zero or a negative number.
    """
    field = evaluate(coefficients, int(height), int(width))
    if not np.all(np.isfinite(field)) or float(field.min()) <= 0.0:
        raise ValueError(f"Shade field {format_coefficients(coefficients)} is not positive over the tile")
    inverse = (1.0 / field).astype(np.float32)
    inverse.flags.writeable = False
    return inverse


def applied_coefficients(attributes: Mapping[str, str]) -> tuple[float, ...] | None:
    """
    The coefficients a reader divides a filter's tiles by: the recorded ``TileShading`` when ``TileShadingFlagged`` is
    True (range above :data:`FLAG_RANGE_QUANTA`, judged when it was recorded), otherwise None (nothing applied).
    """
    if attributes.get('TileShadingFlagged') != 'True':
        return None
    text = attributes.get('TileShading')
    if not text:
        return None
    coefficients = parse_coefficients(text)
    if len(coefficients) != len(TERMS):
        raise ValueError(f"TileShading has {len(coefficients)} coefficients, not {len(TERMS)}: {text}")
    return coefficients


def applied_checksum(attributes: Mapping[str, str]) -> str | None:
    """``TileShadingChecksum`` of the field a reader applies (see :func:`applied_coefficients`), else None."""
    if applied_coefficients(attributes) is None:
        return None
    return attributes.get('TileShadingChecksum')


def max_difference(a: Iterable[float], b: Iterable[float], size: int = 65) -> float:
    """Largest absolute difference of two surfaces over the tile (a ``size`` x ``size`` grid)."""
    return float(np.abs(evaluate(a, size, size) - evaluate(b, size, size)).max())


def clipped_mean(means: NDArray, counts: NDArray, gains: NDArray, clip_sigmas: float = CLIP_SIGMAS,
                 rows_per_slab: int = 16) -> tuple[NDArray, int, int]:
    """
    Per-pixel clipped mean over tiles of gain-corrected reductions.

    ``means`` / ``counts``: (tiles, rows, columns) block means and valid counts; ``gains``: each tile's gain. Pass 1
    is the mean and population sigma over the tiles with a valid value at the pixel; pass 2 the mean of those within
    ``clip_sigmas`` sigma (the plain mean where none is). Worked in row slabs (float64 temporaries stay small).
    Returns the clipped mean (NaN where no tile has data), the number of rejected and of valid tile pixels.
    """
    n, h, w = means.shape
    divisor = np.asarray(gains, dtype=np.float64).reshape(n, 1, 1)
    out = np.full((h, w), np.nan)
    rejected = 0
    total = 0
    for r0 in range(0, h, rows_per_slab):
        r1 = min(h, r0 + rows_per_slab)
        slab = means[:, r0:r1].astype(np.float64) / divisor
        valid = (counts[:, r0:r1] > 0) & np.isfinite(slab)
        slab = np.where(valid, slab, 0.0)
        number = valid.sum(axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            mu = slab.sum(axis=0) / number
            sigma = np.sqrt((np.where(valid, slab - mu, 0.0) ** 2).sum(axis=0) / number)
            keep = valid & (np.abs(slab - mu) <= clip_sigmas * sigma)
            kept = keep.sum(axis=0)
            out[r0:r1] = np.where(kept > 0, np.where(keep, slab, 0.0).sum(axis=0) / np.maximum(kept, 1), mu)
        rejected += int(valid.sum() - keep.sum())
        total += int(valid.sum())
    return out, rejected, total


def fit_surface(image: NDArray, grid: int = FIT_GRID) -> NDArray:
    """
    Least-squares degree-2 surface (:data:`TERMS`) of ``image`` block-averaged to ``grid`` x ``grid`` cells
    (fewer when the image is smaller), NaN pixels left out. Returns the coefficients in the image's units.
    """
    h, w = image.shape
    gh, gw = min(grid, h), min(grid, w)
    finite = np.isfinite(image)
    rows, cols = _edges(h, gh), _edges(w, gw)
    sums = np.add.reduceat(np.add.reduceat(np.where(finite, image, 0.0), rows, axis=0), cols, axis=1)
    counts = np.add.reduceat(np.add.reduceat(finite.astype(np.int64), rows, axis=0), cols, axis=1)
    # Cell centres in the normalized coordinates of the whole tile.
    row_edges = np.append(rows, h)
    col_edges = np.append(cols, w)
    yc = (row_edges[:-1] + row_edges[1:]) / 2.0 / h * 2.0 - 1.0
    xc = (col_edges[:-1] + col_edges[1:]) / 2.0 / w * 2.0 - 1.0
    yy, xx = np.meshgrid(yc, xc, indexing='ij')
    use = counts > 0
    if use.sum() < len(TERMS):
        raise ValueError("Too few cells with data to fit a degree-2 surface")
    design = np.stack([xx[use] ** i * yy[use] ** j for i, j in TERMS], axis=1)
    coefficients, *_ = np.linalg.lstsq(design, sums[use] / counts[use], rcond=None)
    return coefficients


def _box_mean(surface: NDArray, row: int, column: int) -> float:
    h, w = surface.shape
    bh, bw = max(1, round(h * BOX_FRACTION)), max(1, round(w * BOX_FRACTION))
    y = (0, (h - bh) // 2, h - bh)[row]
    x = (0, (w - bw) // 2, w - bw)[column]
    return float(surface[y:y + bh, x:x + bw].mean())


def field_from_reductions(means: NDArray, counts: NDArray, gains: NDArray, min_tiles: int = MIN_TILES,
                          clip_sigmas: float = CLIP_SIGMAS) -> ShadeField | None:
    """
    The shade field of a section from its tiles' reductions and gains (see the module docstring), or None when fewer
    than ``min_tiles`` tiles have data.
    """
    has_data = (counts > 0).reshape(counts.shape[0], -1).any(axis=1)
    tiles = int(has_data.sum())
    if tiles < min_tiles:
        return None
    image, rejected, total = clipped_mean(means[has_data], counts[has_data], np.asarray(gains)[has_data],
                                          clip_sigmas=clip_sigmas)
    raw = fit_surface(image)
    surface = evaluate(raw, EVAL_SIZE, EVAL_SIZE)
    level = float(surface.mean())
    centre = _box_mean(surface, 1, 1)
    ratios = {name: round(_box_mean(surface, r, c) / centre, 6) for name, (r, c) in BOXES.items()}
    return ShadeField(coefficients=tuple(float(c) / level for c in raw), level=level,
                      range_counts=float(surface.max() - surface.min()), tiles=tiles,
                      rejected_fraction=rejected / max(total, 1), ratios=ratios,
                      reduced_shape=(int(means.shape[1]), int(means.shape[2])))


class ShadeAccumulator:
    """
    Holds the block-mean reductions of a section's tiles while the gain solve reads them; :meth:`field` fits the shade
    field once the gains are known.

    Thread-safe for :meth:`add` from a reader pool: each tile owns its slot, and the arrays are allocated once, from
    the first tile's shape. A tile of another shape is left out (and counted in :attr:`skipped`).
    """
    _slots: dict[int, int]
    _lock: threading.Lock
    _long_side: int
    _max_bytes: int
    _source_shape: tuple[int, int] | None
    _means: NDArray | None
    _counts: NDArray | None
    skipped: list[int]

    def __init__(self, tile_ids: Iterable[int], long_side: int = REDUCED_LONG_SIDE,
                 max_bytes: int = MAX_REDUCTION_BYTES) -> None:
        self._slots = {t: k for k, t in enumerate(sorted({int(t) for t in tile_ids}))}
        self._lock = threading.Lock()
        self._long_side = int(long_side)
        self._max_bytes = int(max_bytes)
        self._source_shape = None
        self._means = None
        self._counts = None
        self.skipped = []

    @property
    def shape(self) -> tuple[int, int] | None:
        """Shape of each reduction, once the first tile is in."""
        return None if self._means is None else (int(self._means.shape[1]), int(self._means.shape[2]))

    def _allocate(self, source_shape: tuple[int, int]) -> None:
        shape = reduced_shape(source_shape[0], source_shape[1], len(self._slots), self._long_side, self._max_bytes)
        block = int(np.ceil(source_shape[0] / shape[0])) * int(np.ceil(source_shape[1] / shape[1]))
        self._means = np.full((len(self._slots),) + shape, np.nan, dtype=np.float32)
        self._counts = np.zeros((len(self._slots),) + shape, dtype=np.uint16 if block <= 0xFFFF else np.uint32)
        self._source_shape = source_shape

    def add(self, tile: int, values: NDArray, valid: NDArray) -> None:
        """Reduce one tile into its slot: ``values`` in counts, 0 where ``valid`` is False (no-data pixels)."""
        slot = self._slots.get(int(tile))
        if slot is None:
            return
        source_shape = (int(values.shape[0]), int(values.shape[1]))
        with self._lock:
            if self._means is None:
                self._allocate(source_shape)
            if source_shape != self._source_shape:
                self.skipped.append(int(tile))
                return
        assert self._means is not None and self._counts is not None
        means, counts = block_reduce(values, valid, (self._means.shape[1], self._means.shape[2]))
        self._means[slot] = means
        self._counts[slot] = counts

    def field(self, gains: Mapping[int, float], min_tiles: int = MIN_TILES,
              clip_sigmas: float = CLIP_SIGMAS) -> ShadeField | None:
        """The shade field with each tile divided by its gain (1 for a tile without one); None below ``min_tiles``."""
        if self._means is None or self._counts is None:
            return None
        divisors = np.ones(len(self._slots))
        for tile, slot in self._slots.items():
            gain = gains.get(tile)
            if gain is not None and gain > 0:
                divisors[slot] = float(gain)
        return field_from_reductions(self._means, self._counts, divisors, min_tiles=min_tiles,
                                     clip_sigmas=clip_sigmas)
