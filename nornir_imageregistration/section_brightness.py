"""
Even brightness for a section: one brightness and one shade map per tile, measured before the import quantizes it.

Three things make a captured section uneven, and each is measured by its own step, run once, in this order (settled
with James 2026-12-27 on real RC2-v2 and RC3-v2 sections; the measurements are in ``docs/publication_notes.md``):

1. **Shading** (:meth:`SectionBrightness.shading`): the camera or beam-centring pattern inside every tile. It is
   fitted inside the tiles, before the beam is touched: measured from the overlaps it would swallow the beam's slow
   change. Its left-right and top-bottom tilt follows capture time (RC2 224 drifts from +8% to -4%); its round part is
   one for the section.
2. **Beam** (:meth:`SectionBrightness.beam`): each tile's brightness from its overlaps. Overlaps cannot tell a slow
   change of the beam from accumulated error, so the slow part is kept only as far as the tiles' own brightness shows
   the same change.
3. **Touch-up** (:meth:`SectionBrightness.touch_up`): the tilt still visible in the overlaps after steps 1 and 2.

Areas without tissue are left out (:func:`blank_areas`), and a tile with nothing to measure follows its neighbours. Brightness is relative to the tile with the strongest signal (:meth:`SectionBrightness.anchor`): dimmer
tiles are scaled up to it, and it is not scaled down (James, 2026-12-27).

All measurements use tiles reduced to about :data:`REDUCED_LONG_SIDE` pixels (:func:`reduce_tile`), so a section is
held in memory at 64 KB a tile. Host-only: NumPy and SciPy.
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation, uniform_filter
from scipy.sparse import coo_matrix, csr_matrix, diags, identity
from scipy.sparse.linalg import spsolve

from nornir_imageregistration import tile_gains, tile_shading

#: Version of the method; part of the import's cache, so a changed method is solved again.
METHOD_VERSION = 1
#: Long side of the reduced tiles, pixels: the reduction every test section was measured at (4096 px tiles, 32:1).
REDUCED_LONG_SIDE = 128
#: Fewest pixels, and smallest valid part, of an overlap that is measured (as ``tile_gains.strip_statistic``).
MIN_STRIP_PIXELS, MIN_STRIP_VALID = 16, 0.5
#: Part of an overlap left out along each of its sides (as ``tile_gains.measure_overlaps``).
STRIP_INSET = 0.1
#: Tiles per shading fit along the capture. PROVISIONAL: RC2 224's shading drifts over a few hundred tiles; settle by
#: comparing 50, 100 and 200 over the RC2-v2 test sections.
SHADING_WINDOW_TILES = 100
#: Fewest tiles a window's fit may have, and fewest pure-tissue tiles in it. PROVISIONAL, as above.
MIN_WINDOW_TILES, MIN_FIT_TILES = 25, 20
#: Tiles of capture time the touch-up smooths over. PROVISIONAL: settle with SHADING_WINDOW_TILES.
TOUCH_UP_SIGMA_TILES = 40
#: Fewest overlaps near a tile, in capture time, for the touch-up to say anything about it. PROVISIONAL.
MIN_TOUCH_UP_OVERLAPS = 20
#: Texture (standard deviation over median) below this fraction of the median tile's is blank resin. Measured on 22
#: sections: resin is under 0.1 of it, tissue over 0.3 (``.cursor/issue-handoff/brightness_test.py``).
FLAT_TEXTURE_FRACTION = 0.25
#: Darker than this fraction of the brightness around it is a tear or a fold. PROVISIONAL: on 22 sections their black is
#: 0.35 to 0.55 of the median and few pixels lie at 0.6 to 0.7; settle on the RC2-v2 test sections.
DARK_FRACTION = 0.6
#: Reduced pixels over which a pixel's own texture is measured. PROVISIONAL.
FLAT_WINDOW = 5
#: Reach, in tile pitches, of the agreement with the tiles' own brightness. PROVISIONAL.
AGREEMENT_PITCHES = 1.5
#: Tiles compared with a tile to tell a hole or resin tile from tissue: the two rings around it, in tile pitches.
NEIGHBOUR_PITCHES = 2.6
#: Robust sigmas beyond which a tile or an overlap counts as an outlier (the usual three-sigma rule).
OUTLIER_SIGMAS = 3.0
#: Median absolute deviation to the standard deviation of a normal distribution.
MAD_TO_SIGMA = 1.4826
#: Floors of the outlier scales, log units, so near-perfect data does not reject itself. PROVISIONAL.
MIN_OVERLAP_SIGMA, MIN_TILE_SIGMA = 0.002, 0.005
#: Weight, relative to an overlap, of the tie between tiles captured one after the other: only bridges gaps.
CAPTURE_TIE_WEIGHT = 1e-3
#: Reweighting passes of the beam solve (converged well before on every test section).
HUBER_PASSES = 30
#: A correction may raise the mean overlap mismatch by at most this many percentage points (James's rule for shading and
#: gain corrections, 2026-12-17). The 95th percentile gets the same margin: in a section that is even but for a few dim
#: tiles, the smallest rise in the other overlaps would otherwise leave those tiles dim.
ACCEPT_MARGIN_PERCENT = 0.1


class Overlap(NamedTuple):
    """Brightness of tile j over tile i (left or top) in the area both show, log units."""
    tile_i: int
    tile_j: int
    direction: str
    log_ratio: float


@dataclasses.dataclass(frozen=True)
class BrightnessSolution:
    """What to divide each tile by: ``gains[t]`` times its shade map ``shading[t]`` (``tile_shading`` coefficients)."""
    gains: dict[int, float]
    shading: dict[int, tuple[float, ...]]
    #: Median and 95th percentile brightness difference between neighbours in their overlap, percent.
    mismatch_before: tuple[float, float]
    mismatch_after: tuple[float, float]
    overlaps: int
    #: Tiles without a usable overlap, which follow their neighbours.
    unmeasured: tuple[int, ...]
    #: False when the correction did not improve the overlaps and every tile is left as captured.
    accepted: bool


def reduction_factor(height: float, width: float) -> int:
    """Full-resolution pixels per reduced pixel for tiles of this size."""
    return max(1, round(max(height, width) / REDUCED_LONG_SIDE))


def reduce_tile(counts: NDArray, factor: int, clip: float | None = None) -> NDArray:
    """Block means of ``counts`` (float32); no-data pixels (NaN, 0 and less, or ``clip`` and more) are left out, NaN
    where all are."""
    values = np.asarray(counts)
    if not np.issubdtype(values.dtype, np.floating):
        values = values.astype(np.float32)
    h, w = values.shape[0] // factor, values.shape[1] // factor
    blocks = values[:h * factor, :w * factor].reshape(h, factor, w, factor)
    valid = blocks > 0  # False for NaN
    if clip is not None:
        valid &= blocks < clip
    count = valid.sum(axis=(1, 3))
    total = np.where(valid, blocks, 0).sum(axis=(1, 3), dtype=np.float64)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


class BlankAreas(NamedTuple):
    """Masks of the areas without tissue, each with a margin (:func:`blank_areas`)."""
    unlit: NDArray  # flat and dark: film without any beam
    black: NDArray  # well below the brightness around the tile: a tear, a fold, or a tile exposed too dim
    hole: NDArray  # well below the brightness around the tile and the tile's own: a tear or fold inside a tile
    resin: NDArray  # flat and brighter than tissue


def blank_areas(tiles: NDArray, near: NDArray) -> BlankAreas:
    """
    Find the areas without tissue. ``near`` marks each tile's neighbours.

    The counts of a black tear do not follow the beam, so nothing is measured on it. One tile cannot tell a tear from a
    dim exposure: two overlapping tiles can (:meth:`SectionBrightness.overlaps`), because both see a tear black. Bare
    resin follows the beam, but says nothing about how bright the tissue is.
    """
    level = np.nanmedian(tiles, (1, 2))
    around = np.array([np.nanmedian(level[k]) for k in near])
    filled, size = np.nan_to_num(tiles.astype(np.float64)), (0, FLAT_WINDOW, FLAT_WINDOW)
    mean = uniform_filter(filled, size)
    local = np.sqrt(np.maximum(uniform_filter(filled ** 2, size) - mean ** 2, 0)) / np.maximum(mean, 1)
    flat = local < FLAT_TEXTURE_FRACTION * np.median(local)
    tissue = np.nanmedian(level)
    unlit = flat & (mean < DARK_FRACTION * tissue)
    black = mean < DARK_FRACTION * around[:, None, None]
    hole = mean < DARK_FRACTION * np.fmin(around, level)[:, None, None]
    texture = np.nanstd(tiles, (1, 2)) / level
    has_resin = bool(((texture < FLAT_TEXTURE_FRACTION * np.nanmedian(texture)) & (level > tissue)).any())
    bright = flat & (mean > tissue) if has_resin else np.zeros_like(flat)
    margin = np.ones((1, FLAT_WINDOW, FLAT_WINDOW), dtype=bool)  # what the window itself blurs
    wide = np.ones((1, 2 * FLAT_WINDOW + 1, 2 * FLAT_WINDOW + 1), dtype=bool)
    return BlankAreas(*(binary_dilation(m, margin) for m in (unlit, black, hole)), binary_dilation(bright, wide))


def agreed(a: NDArray, b: NDArray) -> NDArray:
    """The change two log brightnesses both show: the smaller where their signs match, else none."""
    return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def _pitch(positions: NDArray, extent: float) -> float:
    """Distance between neighbouring rows or columns of tiles; the tile's own extent when there is only one."""
    steps = np.diff(np.unique(np.round(positions)))
    steps = steps[steps > extent / 2]  # smaller ones are stage jitter within a row
    return float(np.median(steps)) if steps.size else float(extent)


def _capture_passes(column: NDArray) -> NDArray:
    """The capture pass of each tile, in capture order: runs whose columns advance in one direction."""
    labels, current, direction = np.zeros(len(column), dtype=int), 0, 0.0
    for k in range(1, len(column)):
        step = np.sign(column[k] - column[k - 1])
        if step and step != direction:
            current, direction = current + 1, step
        labels[k] = current
    return np.maximum(labels, min(1, current)) - min(1, current)  # the first column belongs to the pass it starts


class SectionBrightness:
    """
    A section's reduced tiles in capture order, and the separate steps that measure their shading and brightness.

    ``tiles`` holds one reduced tile per row of ``placements`` (counts, NaN for no data), all of one shape.
    """
    tiles: NDArray  # tissue only
    lit: NDArray  # all but unlit film
    black: NDArray  # pixels that are a tear or fold where an overlapping tile is black too
    distance: NDArray  # between tiles, full-resolution pixels
    pitch: float
    near: NDArray  # each tile's neighbours (NEIGHBOUR_PITCHES)
    placements: Sequence[tile_gains.TilePlacement]
    factor: float
    n: int
    x: NDArray
    y: NDArray
    column: NDArray
    capture_pass: NDArray

    def __init__(self, tiles: NDArray, placements: Sequence[tile_gains.TilePlacement], factor: float) -> None:
        self.placements, self.factor, self.n = placements, factor, len(placements)
        self.x = np.array([p.x for p in placements])
        self.y = np.array([p.y for p in placements])
        height, width = placements[0].height, placements[0].width
        self.distance = np.hypot(self.x[:, None] - self.x, self.y[:, None] - self.y)
        self.pitch = float(np.median(np.sort(self.distance, 1)[:, 1]))
        self.near = self.distance <= NEIGHBOUR_PITCHES * self.pitch
        blank = blank_areas(tiles, self.near)
        self.lit, self.black = np.where(blank.unlit, np.nan, tiles).astype(np.float64), blank.black
        self.tiles = np.where(blank.hole | blank.resin, np.nan, self.lit)
        pitch_x, pitch_y = _pitch(self.x, width), _pitch(self.y, height)
        columns = np.round((self.x - self.x.min()) / pitch_x), np.round((self.y - self.y.min()) / pitch_y)
        passes = [_capture_passes(c) for c in columns]
        axis = 0 if passes[0].max() <= passes[1].max() else 1  # the axis the stage advances along slowly
        self.column, self.capture_pass = columns[axis], passes[axis]
        # Pixel positions in tile pitches: a tilt of 1 here is the brightness step between neighbouring tiles.
        self._u = tile_shading.evaluate((0, 1, 0, 0, 0, 0), *tiles.shape[1:]) / 2 * width / pitch_x
        self._v = tile_shading.evaluate((0, 0, 1, 0, 0, 0), *tiles.shape[1:]) / 2 * height / pitch_y
        by_number = dict(enumerate(placements))
        self._strips = [(i, j, direction, *slices) for i, j, direction in tile_gains.neighbour_pairs(by_number)
                        if (slices := tile_gains._strip_slices(by_number[i], by_number[j], factor, STRIP_INSET))]
        self._terms = np.stack([tile_shading.evaluate(row, *tiles.shape[1:]) for row in np.eye(len(tile_shading.TERMS))])

    def overlaps(self, field: NDArray | None = None) -> list[Overlap]:
        """
        The overlaps of the tiles divided by ``field``; tile numbers are positions in capture order.

        The two tiles are compared pixel by pixel and the median ratio is taken, so the edge of a tear or a dark cell
        in the strip, a little displaced between the tiles, spoils a few pixels and not the measurement. Pixels black in
        both are a tear and are left out; black in one only, that tile was exposed too dim, which is measured.
        """
        tiles = np.log(self.lit if field is None else self.lit / field)
        out = []
        for i, j, direction, in_i, in_j in self._strips:
            a, b = tiles[i][in_i], tiles[j][in_j]
            h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
            a, b = a[:h, :w], b[:h, :w]
            tear = self.black[i][in_i][:h, :w] & self.black[j][in_j][:h, :w]
            valid = np.isfinite(a) & np.isfinite(b) & ~tear
            count = int(valid.sum())
            if count < max(MIN_STRIP_PIXELS, MIN_STRIP_VALID * valid.size):
                continue
            out.append(Overlap(i, j, direction, float(np.median(b[valid] - a[valid]))))
        return out

    def _fit(self, members: NDArray, level: NDArray) -> NDArray | None:
        """Shade coefficients of some tiles, or None when too few are pure tissue."""
        part = self.tiles[members]
        field = tile_shading.field_from_reductions(np.nan_to_num(part), np.isfinite(part) * self.factor ** 2,
                                                   level[members], min_tiles=MIN_FIT_TILES)
        return None if field is None else np.array(field.coefficients)

    def shading(self) -> NDArray:
        """
        Step 1: shade coefficients per tile, fitted inside the tiles.

        The tilt is fitted per :data:`SHADING_WINDOW_TILES` of a capture pass and interpolated over capture time. The
        round part is the median of the fits: tiles with dark corners (RC2 224's last ones, over 20% at the bottom)
        otherwise bend it for every tile captured with them.
        """
        level = np.nanmedian(self.tiles, (1, 2))
        level = np.where(np.isfinite(level), level / np.nanmedian(level), 1.0)
        whole = self._fit(np.arange(self.n), level)
        out = np.tile(np.eye(len(tile_shading.TERMS))[0] if whole is None else whole, (self.n, 1))
        fits: dict[int, list[tuple[float, NDArray]]] = {}
        for label in np.unique(self.capture_pass):
            members = np.flatnonzero(self.capture_pass == label)
            windows = np.array_split(members, max(1, round(len(members) / SHADING_WINDOW_TILES)))
            found = [(float(w.mean()), c) for w in windows if len(w) >= MIN_WINDOW_TILES
                     and (c := self._fit(w, level)) is not None]
            if found:
                fits[int(label)] = found
        if not fits:
            return out
        out[:, 3:] = np.median([c for found in fits.values() for _, c in found], axis=0)[3:]
        for label, found in fits.items():
            t = np.flatnonzero(self.capture_pass == label)
            at, c = np.array([f[0] for f in found]), np.stack([f[1] for f in found])
            tilt = np.stack([np.interp(t, at, c[:, k]) for k in range(3)], axis=1)
            if len(found) > 1:  # beyond the outer window centres, carry on along the last slope
                for side, near, far in ((t < at[0], 0, 1), (t > at[-1], -1, -2)):
                    tilt[side] = c[near, :3] + (t[side] - at[near])[:, None] * \
                        (c[far, :3] - c[near, :3]) / (at[far] - at[near])
            out[t, :3] = tilt
        return out

    def fields(self, coefficients: NDArray) -> NDArray:
        """The shade maps of per-tile coefficients on the reduced tiles."""
        return np.tensordot(coefficients, self._terms, 1)

    def _solve(self, overlaps: Sequence[Overlap]) -> NDArray:
        """Log brightness of each tile from the overlaps alone (Huber weights: a disagreeing overlap keeps its pull, so
        error spreads out instead of gathering in a line)."""
        def difference(i: NDArray, j: NDArray) -> csr_matrix:
            rows = np.arange(len(i))
            return coo_matrix((np.r_[np.ones(len(i)), -np.ones(len(i))], (np.r_[rows, rows], np.r_[j, i])),
                              (len(i), self.n)).tocsr()

        ratio = np.array([m.log_ratio for m in overlaps])
        pairs = difference(np.array([m.tile_i for m in overlaps]), np.array([m.tile_j for m in overlaps]))
        tie = difference(np.arange(self.n - 1), np.arange(1, self.n))
        base = CAPTURE_TIE_WEIGHT * tie.T @ tie + 1e-9 * identity(self.n)  # the last only fixes the free constant
        weight, solved = np.ones(len(ratio)), np.zeros(self.n)
        for _ in range(HUBER_PASSES):
            solved = spsolve((pairs.T @ diags(weight) @ pairs + base).tocsc(), pairs.T @ (weight * ratio))
            residual = np.abs(pairs @ solved - ratio)
            sigma = max(MAD_TO_SIGMA * float(np.median(residual)), MIN_OVERLAP_SIGMA)
            weight = np.minimum(1.0, OUTLIER_SIGMAS * sigma / np.maximum(residual, 1e-9))
        return solved - np.median(solved)

    def own_brightness(self, field: NDArray) -> NDArray:
        """Log of each tile's own median brightness relative to the section's; NaN for a tile without data."""
        own = np.log(np.nanmedian(self.tiles / field, (1, 2)))
        return own - np.nanmedian(own)

    def beam(self, field: NDArray, overlaps: Sequence[Overlap]) -> NDArray:
        """
        Step 2: log brightness of each tile, its slow part kept only as far as the tiles' own brightness agrees.

        First the change over capture time (a white stripe's jump between two passes included), then what is left
        across the section. The agreement's own correction is smoothed again, so the rule adds no edges.
        """
        solved, own = self._solve(overlaps), self.own_brightness(field)
        tissue = np.isfinite(own)
        distance, pitch, near = self.distance, self.pitch, self.near
        off = np.array([own[k] - np.median(own[near[k] & tissue]) if tissue[k] else np.nan for k in range(self.n)])
        spread = MAD_TO_SIGMA * float(np.nanmedian(np.abs(off - np.nanmedian(off))))
        tissue &= np.abs(off) < OUTLIER_SIGMAS * max(spread, MIN_TILE_SIGMA)  # leaves out holes and resin
        own = np.where(tissue, own, 0.0)
        weight = np.exp(-0.5 * (distance / (AGREEMENT_PITCHES * pitch)) ** 2) * tissue
        total = weight.sum(1)
        total = np.where(total > 1e-6, total, np.inf)
        in_time = self._change_over_time(solved, own, tissue)
        smooth, own_smooth = weight @ (solved - in_time) / total, weight @ (own - in_time * tissue) / total
        out = solved + weight @ (agreed(smooth, own_smooth) - smooth) / total
        linked = self.linked(overlaps)
        for k in np.flatnonzero(~linked):  # nothing measured: as its neighbours
            reach = max(AGREEMENT_PITCHES * pitch, float(distance[k][linked].min()))
            by_distance = np.exp(-0.5 * (distance[k] / reach) ** 2) * linked
            out[k] = by_distance @ out / by_distance.sum()
        return out

    def _change_over_time(self, solved: NDArray, own: NDArray, tissue: NDArray) -> NDArray:
        """The change over capture time, within a pass and smoothed over a column of tiles, that both show."""
        t = np.arange(self.n)
        column = float(np.median(np.unique(self.column, return_counts=True)[1]))
        weight = np.exp(-0.5 * ((t[:, None] - t) / column) ** 2) * (self.capture_pass[:, None] == self.capture_pass)
        weight = weight * tissue
        weight /= np.maximum(weight.sum(1, keepdims=True), 1e-9)
        return agreed(weight @ solved, weight @ own)

    def linked(self, overlaps: Sequence[Overlap]) -> NDArray:
        """Which tiles have a usable overlap."""
        return np.isin(np.arange(self.n), [k for m in overlaps for k in (m.tile_i, m.tile_j)])

    def touch_up(self, overlaps: Sequence[Overlap], brightness: NDArray) -> NDArray:
        """Step 3: log shade maps left in the overlaps after ``brightness``: the median tilt around each tile's
        capture time, within its pass."""
        out = np.zeros((self.n, *self.tiles.shape[1:]))
        t = np.arange(self.n)
        for direction, axis in ((tile_gains.TOP_BOTTOM, self._v), (tile_gains.LEFT_RIGHT, self._u)):
            found = [m for m in overlaps if m.direction == direction]
            if not found:
                continue
            left = np.array([-(m.log_ratio + brightness[m.tile_i] - brightness[m.tile_j]) for m in found for _ in (0, 1)])
            tile = np.array([k for m in found for k in (m.tile_i, m.tile_j)])
            order = np.argsort(left)
            left, tile = left[order], tile[order]
            weight = np.exp(-0.5 * ((tile - t[:, None]) / TOUCH_UP_SIGMA_TILES) ** 2) * \
                (self.capture_pass[tile] == self.capture_pass[:, None])
            enough = (weight > 1e-3).sum(1) >= MIN_TOUCH_UP_OVERLAPS
            running = np.cumsum(weight, axis=1)
            middle = (running < running[:, -1:] / 2).sum(1)  # the weighted median's place
            tilt = np.where(enough, left[np.minimum(middle, len(left) - 1)], 0.0)
            out += tilt[:, None, None] * axis
        return out

    def coefficients(self, fields: NDArray) -> NDArray:
        """Degree-2 coefficients of per-tile shade maps, by least squares."""
        terms = self._terms.reshape(len(self._terms), -1).T
        return np.linalg.lstsq(terms, fields.reshape(self.n, -1).T, rcond=None)[0].T

    def anchor(self, field: NDArray, brightness: NDArray, linked: NDArray) -> float:
        """
        Log brightness of the tile with the strongest signal, which every other tile is scaled up to.

        The most beam gives the most counts between membrane and cytoplasm, and the most signal over the counting
        noise. A tile counts only as far as its own pixels are as bright as its overlaps say.
        """
        own = np.nan_to_num(self.own_brightness(field), nan=-np.inf)
        return float(np.max(np.minimum(brightness, own)[linked]))


def _mismatch(overlaps: Sequence[Overlap], brightness: NDArray) -> NDArray:
    """Percent brightness difference of each overlap after dividing the tiles by ``exp(brightness)``."""
    return np.array([100 * abs(m.log_ratio + brightness[m.tile_i] - brightness[m.tile_j]) for m in overlaps])


def _summary(mismatch: NDArray) -> tuple[float, float]:
    """Median and 95th percentile; zeros when nothing overlaps."""
    return (float(np.median(mismatch)), float(np.percentile(mismatch, 95))) if mismatch.size else (0.0, 0.0)


def solve(tiles: Mapping[int, NDArray], placements: Mapping[int, tile_gains.TilePlacement],
          factor: float) -> BrightnessSolution:
    """
    Brightness and shade map of each tile of a section, from its tiles reduced by ``factor`` (:func:`reduce_tile`).

    Tile numbers must be in capture order. A tile of another shape than the section's is not measured (gain 1). The
    result is used only when it does not make neighbouring tiles agree less (:data:`ACCEPT_MARGIN_PERCENT`); otherwise
    every tile keeps the brightness it was captured with, ``accepted`` is False, and the caller reports it.
    """
    flat = tuple(float(c) for c in np.eye(len(tile_shading.TERMS))[0])
    numbers = sorted(tiles)
    shapes = [tiles[t].shape for t in numbers]
    usual = max(set(shapes), key=shapes.count) if shapes else None
    ids = [t for t, shape in zip(numbers, shapes) if shape == usual]
    gains, shades = dict.fromkeys(numbers, 1.0), dict.fromkeys(numbers, flat)
    none = BrightnessSolution(gains, shades, (0.0, 0.0), (0.0, 0.0), 0, tuple(numbers), True)
    if len(ids) < 2:
        return none
    stack = np.stack([tiles[t] for t in ids])
    with np.errstate(all='ignore'), warnings.catch_warnings():  # tiles without data, far weights that underflow
        warnings.simplefilter('ignore', RuntimeWarning)
        if not np.isfinite(stack).any():
            return none
        section = SectionBrightness(stack, [placements[t] for t in ids], factor)
        captured = section.overlaps()
        if not captured:
            return none
        before = _mismatch(captured, np.zeros(section.n))
        shade = section.shading()
        field = section.fields(shade)
        shaded = section.overlaps(field)
        if not shaded:
            return none
        brightness = section.beam(field, shaded)
        field = field * np.exp(section.touch_up(shaded, brightness))
        shade = section.coefficients(field)
        field = section.fields(shade)
        final = section.overlaps(field)
        after = _mismatch(final, brightness)
        linked = section.linked(shaded)
        unmeasured = tuple(ids[k] for k in np.flatnonzero(~linked)) + tuple(t for t in numbers if t not in set(ids))
        anchor = section.anchor(field, brightness, linked)
    accepted = bool(np.isfinite(brightness).all() and math.isfinite(anchor) and field.min() > 0 and after.size
                    and after.mean() <= before.mean() + ACCEPT_MARGIN_PERCENT
                    and np.percentile(after, 95) <= np.percentile(before, 95) + ACCEPT_MARGIN_PERCENT)
    if accepted:
        gains.update({t: float(g) for t, g in zip(ids, np.exp(brightness - anchor))})
        shades.update({t: tuple(float(c) for c in row) for t, row in zip(ids, shade)})
    return BrightnessSolution(gains, shades, _summary(before), _summary(after), len(final), unmeasured, accepted)
