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
4. The check (James, 2026-12-10: "for quantized data we should shade correct whenever there is more than one value in
   the shade correction image"): a section is flagged when its correction, applied to a uniform tile at the section's
   mean code and rounded to whole codes, takes more than one value over the tile (:func:`flagged`). Codes are the
   section's level-1 quanta (``noise_crush.shading_quantum``). In effect the surface departs from its mean by at least
   half a quantum somewhere: every range of 1 q or more is flagged, none below 0.5 q. The range (max - min) in quanta
   is still recorded and logged as a diagnostic (RC3-v2: clean sections 0.6-1.0 q, camera-artifact sections 1.3-5.5
   q). Below :data:`MIN_TILES` tiles the mean is tissue, not shading, and nothing is measured. The flag is recorded
   only: every measured field is applied (James, 2026-12-14, RC2-v2 "Yes" and RC3-v2 "Every section"), since a flat
   field changes no code and a real one is wanted where the flag missed it.

Why reductions and not the tiles: the field is a smooth degree-2 surface fitted on a 64 x 64 grid, so per-pixel
clipping at the tile's own resolution buys nothing (validated against RC3's per-pixel method at downsample 4 on a
synthetic ramp-plus-debris section: the ratios agree within 0.002). A 256-pixel reduction is about 0.25 MB a tile in
float32 plus its counts (about 330 MB for an 853-tile section); a section that would need more than
:data:`MAX_REDUCTION_BYTES` is reduced further instead of spilling to disk.

Coordinates: row 0 of a tile array is its top (y = -1), column 0 its left (x = -1); pixel centres sit at
``(index + 0.5) / size * 2 - 1``. Host-only: NumPy.

Each crushed tile of a section with a recorded field also carries it in its own ``nornir_shade`` PNG chunk (James,
q001411, 2026-12-10), so the field travels with the image; the filter attributes stay nornir's source of truth. The
chunk format, for readers outside nornir, is under :data:`SHADE_PNG_TEXT_KEY`.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: Version of the method below; part of every recorded field, so a changed method can be told apart.
#: 2: tiles holding a large content edge are left out of the fit (:data:`MIXED_TILE_RANGE_RATIO`).
FIELD_VERSION = 2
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
#: A tile whose own degree-2 surface (divided by its mean) spans more than this many times the median tile's is left
#: out of the field: it holds a large-scale content edge, not shading. RC2-v2 0011 (2026-12-14): the 18-21 tiles across
#: the diagonal tissue/resin boundary span about 1.5 against 0.1 for tissue, and their shared orientation printed a
#: 6.06 q ramp into the field (overlap mismatch 1.1% raw, 8.1% corrected); without them the field is 0.86 q. Real
#: shading is in every tile, so it raises the median too and no tile of a shaded section stands out. RC2's sweep
#: (2026-12-14): 4 left out 15 of 0011's 18 boundary tiles (1.81 q, mismatch 1.73%); 3 leaves out all 18 plus 7
#: (0.90 q, 1.20%) and only 2-3 tiles of 0033/0377/0224, whose correction is unchanged (0.354%, 1.07%); 2 starts taking
#: real tiles (19 on 0033, 197 of 883 on 1379).
MIXED_TILE_RANGE_RATIO = 3.0
#: ... and spans at least this fraction of its mean, so near-flat sections (median ~0) leave no tile out.
MIXED_TILE_MIN_RANGE = 0.05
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
    #: Tiles with data left out as holding a large content edge (:func:`mixed_tiles`).
    mixed_tiles: int = 0

    def range_quanta(self, quantum: float) -> float:
        """The surface's range in crush quanta of ``quantum`` counts (``noise_crush.shading_quantum``)."""
        return self.range_counts / float(quantum)

    def mean_code(self, quantum: float, offset: float = 0.0) -> float:
        """
        The section's mean as a code position, ``(level - offset) / quantum``: the crush stores counts ``c`` as code
        ``floor((c - offset) / quantum)``. As recorded (``TileShadingMeanCode``), rounded by :func:`format_mean_code`.
        """
        return float(format_mean_code((self.level - float(offset)) / float(quantum)))

    def corrected_codes(self, quantum: float, offset: float = 0.0) -> tuple[int, int]:
        """:func:`corrected_codes` of this field as recorded (coefficients and mean code rounded as on the filter)."""
        return corrected_codes(parse_coefficients(self.coefficients_text()), self.mean_code(quantum, offset),
                               code_half(quantum, offset))

    def flagged(self, quantum: float, offset: float = 0.0) -> bool:
        """Whether the correction changes a uniform tile at the mean code by a whole code somewhere (:func:`flagged`)."""
        low, high = self.corrected_codes(quantum, offset)
        return low != high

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
                   version=int(values.get('version', FIELD_VERSION)), mixed_tiles=int(values.get('mixed_tiles', 0)))

    def coefficients_text(self) -> str:
        """The normalized coefficients as recorded on a filter (comma-separated, :data:`TERMS` order)."""
        return format_coefficients(self.coefficients)

    def describe(self, quantum: float | None, offset: float = 0.0) -> str:
        """
        One log line: tiles, range (in quanta when ``quantum`` is known), the codes a uniform tile at the mean code
        takes once corrected and the flag, the box ratios and the clip.
        """
        if quantum:
            size = f"range {self.range_quanta(quantum):.2f} q (q = {quantum:.1f} counts), " \
                   f"mean code {self.mean_code(quantum, offset):.2f} "
            try:
                low, high = self.corrected_codes(quantum, offset)
                size += f"corrected to codes {low}-{high}, flagged {'yes' if low != high else 'no'}"
            except ValueError as error:
                size += f"not corrected ({error})"
        else:
            size = f"range {100.0 * self.range_counts / self.level:.2f}% of the mean (no crush quantum: not flagged)"
        ratios = ', '.join(f"{name} {value:.3f}" for name, value in self.ratios.items())
        left_out = f" ({self.mixed_tiles} edge tiles left out)" if self.mixed_tiles else ""
        return (f"{self.tiles} tiles{left_out}, {size}; vs centre: {ratios}; "
                f"{100.0 * self.rejected_fraction:.2f}% clipped")


def format_coefficients(coefficients: Iterable[float]) -> str:
    """Comma-separated coefficients rounded to 1e-6 (relative to a mean of 1: far below a crush quantum)."""
    return ','.join(f"{float(c):.6f}" for c in coefficients)


def parse_coefficients(text: str) -> tuple[float, ...]:
    """Inverse of :func:`format_coefficients`."""
    return tuple(float(v) for v in text.split(','))


def format_mean_code(value: float) -> str:
    """A mean code as recorded (``TileShadingMeanCode``): 1e-3 of a code, far below the half code the rule tests."""
    return f"{float(value):.3f}"


def code_half(quantum: float, offset: float = 0.0) -> float:
    """
    ``h`` of the crush's bin centres in codes: code ``c`` reads back as counts ``(c + h) * quantum``, with
    ``h = 0.5 + offset / quantum`` (``noise_crush.uncrush``; the ``k * max_code`` of ``apply_unit_shading``).
    """
    return 0.5 + float(offset) / float(quantum)


def field_extremes(coefficients: Iterable[float]) -> tuple[float, float]:
    """
    Exact minimum and maximum of a degree-2 surface (:data:`TERMS` order) over the closed tile square [-1, 1]^2.

    Candidates: the four corners, the stationary point of each edge (a quadratic in one variable) and the interior
    stationary point; the extremes of a quadratic over a square are among them. The pixel centres a reader evaluates
    lie inside the square, half a pixel in from its edges, so these bound every tile size and level (the difference
    is a half-pixel step of a field that changes a few percent across the tile).
    """
    c0, c1, c2, c3, c4, c5 = (float(c) for c in coefficients)

    def value(x: float, y: float) -> float:
        return c0 + c1 * x + c2 * y + c3 * x * x + c4 * x * y + c5 * y * y

    points = [(x, y) for x in (-1.0, 1.0) for y in (-1.0, 1.0)]
    for s in (-1.0, 1.0):
        if c5 != 0.0:  # edge x = s: c5 y^2 + (c2 + c4 s) y + ...
            y = -(c2 + c4 * s) / (2.0 * c5)
            if -1.0 <= y <= 1.0:
                points.append((s, y))
        if c3 != 0.0:  # edge y = s: c3 x^2 + (c1 + c4 s) x + ...
            x = -(c1 + c4 * s) / (2.0 * c3)
            if -1.0 <= x <= 1.0:
                points.append((x, s))
    det = 4.0 * c3 * c5 - c4 * c4
    if det != 0.0:  # gradient zero: 2 c3 x + c4 y = -c1, c4 x + 2 c5 y = -c2
        x = (-c1 * 2.0 * c5 + c2 * c4) / det
        y = (-c2 * 2.0 * c3 + c1 * c4) / det
        if -1.0 <= x <= 1.0 and -1.0 <= y <= 1.0:
            points.append((x, y))
    values = [value(x, y) for x, y in points]
    return min(values), max(values)


def corrected_codes(coefficients: Iterable[float], mean_code: float, half: float = 0.5) -> tuple[int, int]:
    """
    Lowest and highest code a uniform tile at the section's mean code takes once divided by the shade field.

    The uniform tile holds code ``floor(mean_code)`` (the crush floors), which reads back as ``(code + half)`` quanta
    (:func:`code_half`). Divided by the field ``f`` and rounded to a code as assembly writes it
    (``noise_crush.apply_unit_shading`` then ``codes_from_unit_image``): ``rint((code + half) / f - half)``. The result
    is monotonic in ``f``, so the field's exact extremes over the tile (:func:`field_extremes`) give the lowest and
    highest. ValueError when the field is not positive over the tile (not a shade field; readers refuse it too).
    """
    low_f, high_f = field_extremes(coefficients)
    if not (np.isfinite(low_f) and np.isfinite(high_f)) or low_f <= 0.0:
        raise ValueError(f"Shade field {format_coefficients(coefficients)} is not positive over the tile")
    base = math.floor(float(mean_code)) + float(half)
    ends = [int(np.rint(base / f - float(half))) for f in (low_f, high_f)]
    return min(ends), max(ends)


def flagged(coefficients: Iterable[float], mean_code: float, half: float = 0.5) -> bool:
    """
    The flag rule (James, 2026-12-10): correct a section when its correction of a uniform tile at its mean code takes
    more than one code value over the tile (:func:`corrected_codes`). ``mean_code`` and ``half`` in the section's
    level-1 quanta (``TileShadingMeanCode``; :func:`code_half` of the filter's step and offset).
    """
    low, high = corrected_codes(coefficients, mean_code, half)
    return low != high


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


def divide_by_field(values: NDArray, coefficients: Sequence[float]) -> None:
    """Divide a floating-point tile by its own shade field, in place and row by row, so no second full-size array."""
    c = dict(zip(TERMS, coefficients))
    height, width = values.shape
    x = _axis(width)
    level_row = c[0, 0] + c[1, 0] * x + c[2, 0] * x * x
    tilt = c[0, 1] + c[1, 1] * x
    for row, y in zip(values, _axis(height)):
        row /= (level_row + tilt * y + c[0, 2] * y * y).astype(values.dtype)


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
    The coefficients a reader divides a filter's tiles by: the recorded ``TileShading``, on every section that has one
    (James, 2026-12-14: every section; ``TileShadingFlagged`` is a recorded judgement only), otherwise None.
    """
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


#: Keyword of the PNG ``tEXt`` chunk that carries a section's shade field in each of its crushed tiles (format 1)::
#:
#:     {"checksum": "<TileShadingChecksum>", "coefficients": [c0, c1, c2, c3, c4, c5],
#:      "coordinates": "<SHADE_COORDINATES>", "flagged": true, "terms": ["1", "x", "y", "x^2", "xy", "y^2"],
#:      "version": 1}
#:
#: - ``coefficients``: the field ``f(x, y) = c0 + c1 x + c2 y + c3 x^2 + c4 x y + c5 y^2`` (``terms`` order), the
#:   section's degree-2 surface normalized to mean 1 over the tile; the filter's ``TileShading`` values, exactly.
#: - ``coordinates``: x and y of the pixel at row ``r``, column ``c`` of *this* image are
#:   ``x = (c + 0.5) / width * 2 - 1`` and ``y = (r + 0.5) / height * 2 - 1``; row 0 is the PNG's top row, width and
#:   height are this image's own. A tile at any pyramid level covers the same piece of the section as at level 1, so
#:   the same six numbers serve every level, evaluated on that level's pixel grid.
#: - ``flagged``: whether the field moves a uniform tile at the section's mean code by a whole code (:func:`flagged`);
#:   a judgement only. Since 2026-12-14 assembled images and tilesets are divided by the field whatever its flag; a
#:   reader that wants to match them does the same.
#: - ``checksum``: the filter's ``TileShadingChecksum``; equal on two tiles means the same field.
#:
#: Applying it, as every nornir float read does (``LoadImage`` -> ``noise_crush.apply_tile_metadata``: the gain, then
#: ``noise_crush.apply_unit_shading``): from the same image's ``nornir_crush`` chunk take ``step``, ``offset``,
#: ``bits`` (``max_code = 2**bits - 1``) and the TileGains ``gain`` (1 when absent), and let
#: ``h = 0.5 + offset / step``. A stored code ``q`` holds counts ``(q + h) * step``; corrected for gain and shading,
#:
#:     counts' = (q + h) * step / (gain * f(x, y))
#:     code'   = (q + h) / (gain * f(x, y)) - h        (same quanta; nornir writes rint(code') clipped to 0..max_code)
#:
#: Codes 0 and ``max_code`` are clipped (no measured value): nornir sets them to the corrected tile's minimum and
#: maximum, so they stay uniform extrema that registration leaves out.
#:
#: Cost: ``f`` depends only on the image's size, so evaluate ``inv = 1 / f`` once per section and tile size (nornir:
#: :func:`inverse_field`, float32, cached; all tiles of a level share one size), never per tile. Per tile, ``a[q] =
#: (q + h) / gain`` is a table of ``2**bits`` entries; per pixel the correction is then one multiply-add,
#: ``code' = a[q] * inv[r, c] - h``. nornir works the same in float32 on ``unit = q / max_code``: the gain gives
#: ``unit = a[q] / max_code - k``, then ``unit' = (unit + k) * inv - k`` with ``k = h / max_code``.
#:
#: Written by the import (gain-first sections, as each tile is written) and by TileGains (every level of every
#: section with a recorded field, spliced in without re-encoding pixels); BuildTilePyramids copies it to each level it
#: builds. Exported tilesets carry no ``nornir_shade`` chunk: their pixels already have the correction.
SHADE_PNG_TEXT_KEY = 'nornir_shade'
#: Version of the ``nornir_shade`` chunk format above.
SHADE_CHUNK_VERSION = 1
#: Names of :data:`TERMS` as the chunk lists them.
SHADE_TERM_NAMES: tuple[str, ...] = ('1', 'x', 'y', 'x^2', 'xy', 'y^2')
#: The coordinate convention, as the chunk states it.
SHADE_COORDINATES = ('x = (column + 0.5) / width * 2 - 1, y = (row + 0.5) / height * 2 - 1; '
                     'row 0 is the top row; width and height are this image\'s')


@dataclasses.dataclass(frozen=True)
class ShadeChunk:
    """The content of a tile's ``nornir_shade`` chunk (:data:`SHADE_PNG_TEXT_KEY`)."""
    coefficients: tuple[float, ...]
    flagged: bool
    checksum: str
    version: int = SHADE_CHUNK_VERSION

    def to_text(self) -> str:
        """The chunk's JSON text (keys sorted, so equal fields give equal bytes)."""
        return json.dumps({'version': self.version, 'terms': list(SHADE_TERM_NAMES),
                           'coefficients': [float(c) for c in self.coefficients],
                           'coordinates': SHADE_COORDINATES, 'flagged': bool(self.flagged),
                           'checksum': self.checksum}, sort_keys=True)

    @classmethod
    def from_text(cls, text: str) -> ShadeChunk:
        """Parse a chunk's JSON text; ValueError for a format version this code does not know or a wrong term count."""
        values = json.loads(text)
        version = int(values.get('version', 0))
        if version != SHADE_CHUNK_VERSION:
            raise ValueError(f"nornir_shade chunk version {version} is not {SHADE_CHUNK_VERSION}")
        coefficients = tuple(float(c) for c in values['coefficients'])
        if len(coefficients) != len(TERMS):
            raise ValueError(f"nornir_shade chunk has {len(coefficients)} coefficients, not {len(TERMS)}")
        return cls(coefficients=coefficients, flagged=bool(values['flagged']), checksum=str(values['checksum']),
                   version=version)


def shade_chunk_from_attributes(attributes: Mapping[str, str]) -> ShadeChunk | None:
    """
    The ``nornir_shade`` chunk of a filter's tiles, from its recorded field (``TileShading``, ``TileShadingFlagged``,
    ``TileShadingChecksum``); None when the filter has no complete record (its tiles carry no chunk).
    """
    text = attributes.get('TileShading')
    flag = attributes.get('TileShadingFlagged')
    checksum = attributes.get('TileShadingChecksum')
    if not text or flag is None or not checksum:
        return None
    coefficients = parse_coefficients(text)
    if len(coefficients) != len(TERMS):
        raise ValueError(f"TileShading has {len(coefficients)} coefficients, not {len(TERMS)}: {text}")
    return ShadeChunk(coefficients=coefficients, flagged=flag == 'True', checksum=checksum)


def shade_chunk_text_from_attributes(attributes: Mapping[str, str]) -> str | None:
    """:meth:`ShadeChunk.to_text` of :func:`shade_chunk_from_attributes`, or None."""
    chunk = shade_chunk_from_attributes(attributes)
    return None if chunk is None else chunk.to_text()


def shade_chunk_checksum(text: str | None) -> str | None:
    """Digest of a chunk's text (what a filter records once every tile carries it), None for no chunk."""
    return None if text is None else hashlib.md5(text.encode('latin-1')).hexdigest()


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


def tile_surface_ranges(means: NDArray, counts: NDArray, size: int = 33) -> NDArray:
    """
    Each tile's own degree-2 surface range (max - min over the tile) divided by its mean; NaN for a tile without
    enough data (a tile's gain scales its surface and its mean alike, so it cancels). Host-only: NumPy.
    """
    out = np.full(means.shape[0], np.nan)
    for k in range(means.shape[0]):
        reduced = np.where(counts[k] > 0, means[k].astype(np.float64), np.nan)
        level = float(np.nanmean(reduced)) if np.isfinite(reduced).any() else float('nan')
        if not np.isfinite(level) or level <= 0:
            continue
        try:
            surface = evaluate(fit_surface(reduced / level, grid=min(FIT_GRID, 16)), size, size)
        except ValueError:
            continue
        out[k] = float(surface.max() - surface.min())
    return out


def mixed_tiles(means: NDArray, counts: NDArray, ratio: float = MIXED_TILE_RANGE_RATIO) -> NDArray:
    """
    Tiles to leave out of the field: their own surface spans more than ``ratio`` times the median tile's
    (:data:`MIXED_TILE_RANGE_RATIO`) and at least :data:`MIXED_TILE_MIN_RANGE`, i.e. they hold a large content edge
    such as tissue against empty resin.
    """
    ranges = tile_surface_ranges(means, counts)
    finite = np.isfinite(ranges)
    if not finite.any():
        return np.zeros(means.shape[0], dtype=bool)
    median = float(np.median(ranges[finite]))
    return finite & (ranges > max(ratio * median, MIXED_TILE_MIN_RANGE))


def field_from_reductions(means: NDArray, counts: NDArray, gains: NDArray, min_tiles: int = MIN_TILES,
                          clip_sigmas: float = CLIP_SIGMAS) -> ShadeField | None:
    """
    The shade field of a section from its tiles' reductions and gains (see the module docstring), or None when fewer
    than ``min_tiles`` tiles have data.
    """
    has_data = (counts > 0).reshape(counts.shape[0], -1).any(axis=1)
    if int(has_data.sum()) < min_tiles:
        return None
    mixed = has_data & mixed_tiles(means, counts)
    use = has_data & ~mixed
    tiles = int(use.sum())
    if tiles < min_tiles:
        return None
    image, rejected, total = clipped_mean(means[use], counts[use], np.asarray(gains)[use],
                                          clip_sigmas=clip_sigmas)
    raw = fit_surface(image)
    surface = evaluate(raw, EVAL_SIZE, EVAL_SIZE)
    level = float(surface.mean())
    centre = _box_mean(surface, 1, 1)
    ratios = {name: round(_box_mean(surface, r, c) / centre, 6) for name, (r, c) in BOXES.items()}
    return ShadeField(coefficients=tuple(float(c) / level for c in raw), level=level,
                      range_counts=float(surface.max() - surface.min()), tiles=tiles,
                      rejected_fraction=rejected / max(total, 1), ratios=ratios,
                      reduced_shape=(int(means.shape[1]), int(means.shape[2])), mixed_tiles=int(mixed.sum()))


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
