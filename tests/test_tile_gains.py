"""Per-tile brightness gains (nornir_imageregistration.tile_gains) on synthetic sections with known gains."""
import itertools
import os
import unittest

import numpy as np
from nornir_imageregistration import tile_gains
from nornir_imageregistration.tile_gains import TilePlacement
from scipy import ndimage

TILE = 128
PITCH = 112  # 16 px overlap


def make_section(rows: int, cols: int, gain_of, shading: float = 0.0, seed: int = 1):
    """Tiles cut from one textured field; tile counts = field * gain * vignetting. Capture order is column-major."""
    rng = np.random.default_rng(seed)
    height, width = PITCH * (rows - 1) + TILE, PITCH * (cols - 1) + TILE
    # Fine texture at about 20% contrast, like tissue at a coarse pyramid level.
    field = 1000.0 + 1000.0 * ndimage.gaussian_filter(rng.standard_normal((height, width)), 1.5)
    field = np.clip(field, 200.0, None)
    yy, xx = np.mgrid[0:TILE, 0:TILE]
    vignette = 1.0 - shading * (((yy - TILE / 2) / (TILE / 2)) ** 2 + ((xx - TILE / 2) / (TILE / 2)) ** 2)
    placements, tiles = {}, {}
    tile_id = 0
    for c in range(cols):
        for r in range(rows):
            y, x = r * PITCH, c * PITCH
            placements[tile_id] = TilePlacement(y, x, TILE, TILE)
            tiles[tile_id] = field[y:y + TILE, x:x + TILE] * gain_of(tile_id, r, c) * vignette
            tile_id += 1
    return placements, tiles


def detrend(placements, gains: dict[int, float]) -> dict[int, float]:
    """Remove the quadratic trend over tile centres from log gains: what solve_tile_gains returns by convention."""
    ids = sorted(gains)
    centre = np.array([[placements[t].y + placements[t].height / 2, placements[t].x + placements[t].width / 2]
                       for t in ids])
    centre -= centre.mean(axis=0)
    centre /= np.maximum(np.abs(centre).max(axis=0), 1.0)
    u, v = centre[:, 1], centre[:, 0]
    basis = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v], axis=1)
    log_gain = np.log([gains[t] for t in ids])
    coef, *_ = np.linalg.lstsq(basis, log_gain, rcond=None)
    return dict(zip(ids, np.exp(log_gain - basis @ coef)))


class TestTileGains(unittest.TestCase):

    def assert_relative_gains(self, result, expected: dict[int, float], tolerance: float = 0.01):
        """Gains match the expected ones up to a common factor."""
        ids = sorted(expected)
        got = np.array([result.gains[t] for t in ids])
        want = np.array([expected[t] for t in ids])
        ratio = (got / want) / np.median(got / want)
        self.assertLess(float(np.max(np.abs(ratio - 1.0))), tolerance, f"worst {ratio.min():.4f}..{ratio.max():.4f}")

    def test_resume_step_is_recovered(self):
        """A pass that resumes 35% darker (RC2 white stripe) gives two gain levels, not a gradient."""
        rows, cols = 6, 8
        half = rows * cols // 2

        def gain(t, r, c):
            return 1.0 if t < half else 0.65

        placements, tiles = make_section(rows, cols, gain)
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=50, high=1e9)
        # By convention the gains carry no quadratic trend over the section, so they are the true gains minus that
        # trend. On this 8-column toy the step projects strongly onto the trend; on a 30-column section much less.
        self.assert_relative_gains(result, detrend(placements, {t: gain(t, 0, 0) for t in tiles}), tolerance=0.01)
        self.assertEqual(result.pairs_rejected, 0)

    def test_resume_step_beyond_the_large_step_limit_is_recovered(self):
        """A pass that resumes at 0.45x (a step above LARGE_STEP_LOG_RATIO) is one stretch of the capture: its step is
        a gain and is corrected, unlike the same step at one place over several capture runs (RC3 1217)."""
        rows, cols = 6, 8
        half = rows * cols // 2

        def gain(t, r, c):
            return 1.0 if t < half else 0.45

        placements, tiles = make_section(rows, cols, gain)
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=50, high=1e9)
        self.assert_relative_gains(result, detrend(placements, {t: gain(t, 0, 0) for t in tiles}), tolerance=0.01)

    def test_resume_step_on_a_wide_section(self):
        """On a section as wide as RC2's (32 columns) the seam keeps nearly all of its step."""
        rows, cols = 4, 32
        half = rows * cols // 2

        def gain(t, r, c):
            return 1.0 if t < half else 0.65

        placements, tiles = make_section(rows, cols, gain)
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=50, high=1e9)
        left = np.median([result.gains[t] for t in range(half - rows, half)])
        right = np.median([result.gains[t] for t in range(half, half + rows)])
        # About 2% of the step is left: its projection on the planar trend (see solve_tile_gains).
        self.assertAlmostEqual(right / left, 0.65, delta=0.65 * 0.03)

    def test_shading_is_not_read_as_gain(self):
        """Vignetting with equal gains must give gains near 1, not a compounding ramp along rows and columns."""
        placements, tiles = make_section(6, 8, lambda t, r, c: 1.0, shading=0.25)
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=50, high=1e9)
        gains = np.array([result.gains[t] for t in sorted(result.gains)]).reshape(8, 6)  # columns of 6 tiles
        # Strong vignetting (25% at the corners) leaves ~1% noise per overlap; what must not happen is a ramp that
        # compounds along rows or columns (RC3 0800 trial without shading constants: gains 0.1-80).
        self.assertLess(float(gains.max() / gains.min()), 1.08)
        column_means = gains.mean(axis=1)
        self.assertLess(float(column_means.max() / column_means.min()), 1.05)

    def test_misplaced_tile_pairs_are_rejected(self):
        """A tile showing unrelated tissue gives disagreeing ratios; they are dropped, not averaged in."""
        placements, tiles = make_section(6, 8, lambda t, r, c: 1.0 + 0.01 * (t % 5))
        rng = np.random.default_rng(7)
        tiles[20] = np.clip(1000.0 + 4000.0 * ndimage.gaussian_filter(rng.standard_normal((TILE, TILE)), 2.0), 200, None) * 1.8
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=50, high=1e9)
        self.assertGreater(result.pairs_rejected, 0)
        expected = detrend(placements, {t: 1.0 + 0.01 * (t % 5) for t in tiles})
        expected.pop(20)
        self.assert_relative_gains(result, expected, tolerance=0.01)

    def test_blank_tile_takes_capture_neighbours_gain(self):
        """A tile with no tissue has no usable overlap; the temporal prior gives it its capture neighbours' gain."""
        def gain(t, r, c):
            return 0.8 if t >= 24 else 1.0

        placements, tiles = make_section(6, 8, gain)
        tiles[30] = np.zeros((TILE, TILE))
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=50, high=1e9)
        self.assertIn(30, result.tiles_without_pairs)
        neighbours = np.sqrt(result.gains[29] * result.gains[31])
        self.assertAlmostEqual(result.gains[30] / neighbours, 1.0, delta=0.03)

    def test_tile_without_overlaps_keeps_a_sane_gain(self):
        """Regression (RC2 1226): a tile without overlaps came out at gain 4e-16 while a hard gauge row pushed the
        sum of all log gains into it. It must stay near its capture neighbours."""
        placements, tiles = make_section(6, 8, lambda t, r, c: 0.5 + 0.004 * t)
        tiles[30] = np.zeros((TILE, TILE))
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=50, high=1e9)
        self.assertIn(30, result.tiles_without_pairs)
        self.assertAlmostEqual(result.gains[30] / np.sqrt(result.gains[29] * result.gains[31]), 1.0, delta=0.03)
        self.assertGreater(min(result.gains.values()), 0.5)

    def test_neighbour_pairs_skip_diagonals(self):
        placements = {0: TilePlacement(0, 0, 100, 100), 1: TilePlacement(0, 90, 100, 100),
                      2: TilePlacement(90, 0, 100, 100), 3: TilePlacement(90, 90, 100, 100)}
        pairs = tile_gains.neighbour_pairs(placements)
        self.assertEqual(sorted(pairs), [(0, 1, 'LR'), (0, 2, 'TB'), (1, 3, 'TB'), (2, 3, 'LR')])

    def test_checksum_is_stable(self):
        placements, tiles = make_section(4, 4, lambda t, r, c: 1.0)
        a = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=50, high=1e9)
        b = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=50, high=1e9)
        self.assertEqual(a.checksum(), b.checksum())



class TestDimRunBesideBrightTiles(unittest.TestCase):
    """RC1 section 120: a dying beam leaves a run of tiles whose strips vary far more across the tile than one gain fits.

    Built from overlap measurements directly: the dim tiles fall off 4x from their left edge to their right, so the
    overlap on one side suggests a gain 4x lower than on the other, and neither fits the bright neighbours' ratios.
    """

    ROWS, COLS = 12, 12
    DIM = frozenset(range(75, 79))  # column 6, rows 3-6 of 12 (capture order is column-major)
    TRUE = 0.06

    def solve(self):
        rng = np.random.default_rng(3)
        ids = list(range(self.ROWS * self.COLS))
        gain = {t: (self.TRUE if t in self.DIM else 1.0) for t in ids}
        measurements = []
        for c in range(self.COLS):
            for r in range(self.ROWS):
                t = c * self.ROWS + r
                for dc, dr, direction in ((1, 0, tile_gains.LEFT_RIGHT), (0, 1, tile_gains.TOP_BOTTOM)):
                    if c + dc >= self.COLS or r + dr >= self.ROWS:
                        continue
                    u = (c + dc) * self.ROWS + r + dr
                    lr = direction == tile_gains.LEFT_RIGHT
                    f_i = 1.6 if (lr and t in self.DIM) else 1.0
                    f_j = 0.4 if (lr and u in self.DIM) else 1.0
                    tissue = 1000.0 * np.exp(0.01 * rng.standard_normal())
                    measurements.append(tile_gains.OverlapMeasurement(
                        t, u, direction, tissue * gain[t] * f_i,
                        tissue * gain[u] * f_j * np.exp(0.01 * rng.standard_normal()), 10000))
        centres = {t: ((t % self.ROWS) * 3000.0, (t // self.ROWS) * 3000.0) for t in ids}
        return tile_gains.solve_tile_gains(measurements, ids, capture_order=ids, positions=centres)

    def test_bright_neighbours_keep_their_gain(self):
        """Overlaps with the dim run disagree; the bright tiles beside it must stay with their own agreeing overlaps."""
        result = self.solve()
        bright = np.array([g for t, g in result.gains.items() if t not in self.DIM])
        self.assertTrue(0.8 < bright.min() and bright.max() < 1.25, f"{bright.min():.3f}..{bright.max():.3f}")

    def test_dim_run_is_estimated_as_dim(self):
        result = self.solve()
        for t in self.DIM:
            self.assertTrue(0.03 < result.gains[t] < 0.15, f"tile {t}: {result.gains[t]:.4f}")

    def test_detached_block_has_a_bounded_level(self):
        """A block the overlaps cannot connect (a blank column between) stays near its capture neighbours."""
        placements, tiles = make_section(6, 8, lambda t, r, c: 1.0 if c < 4 else 0.5)
        for t in range(24, 30):  # column 4 blank: the two halves share no overlap
            tiles[t] = np.zeros((TILE, TILE))
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=50, high=1e9)
        gains = np.array(list(result.gains.values()))
        self.assertTrue(0.1 < gains.min() and gains.max() < 10.0, f"{gains.min():.3g}..{gains.max():.3g}")

    def test_one_dim_tile_among_agreeing_ones_is_still_a_gain_not_an_outlier(self):
        placements, tiles = make_section(6, 8, lambda t, r, c: 0.1 if t == 20 else 1.0)
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=0.5, high=1e9)
        self.assertLess(abs(np.log(result.gains[20] / 0.1)), 0.3)


class TestTilesWithNoUsableOverlap(unittest.TestCase):
    """RC3 section 516 (a partial section with holes): the overlap strips of a few tiles disagree with every neighbour."""

    FIXTURE = os.path.join(os.path.dirname(__file__), 'fixtures', 'rc3_516_overlaps.npz')

    def test_a_tile_with_all_overlaps_rejected_takes_its_neighbours_level_not_a_runaway(self):
        """Tiles 513 and 614 have normal raw brightness but all four overlaps rejected; they came out at 5e-6 and 56."""
        z = np.load(self.FIXTURE)
        measurements = [tile_gains.OverlapMeasurement(
            int(a), int(b), tile_gains.LEFT_RIGHT if lr else tile_gains.TOP_BOTTOM, float(si), float(sj), int(p))
            for a, b, lr, si, sj, p in zip(z['tile_i'], z['tile_j'], z['left_right'], z['stat_i'], z['stat_j'],
                                           z['pixels'])]
        ids = [int(t) for t in z['ids']]
        centres = {t: (float(y), float(x)) for t, y, x in zip(ids, z['centre_y'], z['centre_x'])}
        result = tile_gains.solve_tile_gains(measurements, ids, capture_order=ids, positions=centres)
        gains = result.gains
        self.assertTrue(0.4 < min(gains.values()) and max(gains.values()) < 2.5,
                        f"{min(gains.values()):.3g}..{max(gains.values()):.3g}")
        for tile in (513, 614):
            self.assertTrue(0.5 < gains[tile] < 2.0, f"tile {tile}: {gains[tile]:.4g}")


def _measurements_from_fixture(path: str):
    z = np.load(path)
    measurements = [tile_gains.OverlapMeasurement(
        int(a), int(b), tile_gains.LEFT_RIGHT if lr else tile_gains.TOP_BOTTOM, float(si), float(sj), int(p))
        for a, b, lr, si, sj, p in zip(z['tile_i'], z['tile_j'], z['left_right'], z['stat_i'], z['stat_j'], z['pixels'])]
    ids = [int(t) for t in z['ids']]
    centres = {t: (float(y), float(x)) for t, y, x in zip(ids, z['centre_y'], z['centre_x'])}
    return measurements, ids, centres


class TestContentChangeIsNotAGain(unittest.TestCase):
    """RC3 1217 (overlaps from its raw tiles, as ImportIDoc measured them on nornir 1.7.45). Film around a hole read
    about 25k counts in tiles 388-389, 408-409 and 425-426 (three separate capture runs) and 47k in the tiles captured
    next to them, at the same place (0.52-0.55x on every overlap of that region), while tiles 410 and 424 matched their
    tissue neighbours to 3-7% on their other strips. The block hung on one accepted overlap, 426-427 at 3.3x (426's
    specimen edge against 427's film), and tile 416 on one, 416-408: the solve set the block to 0.33 and, through the
    capture-order ties, 424 to 0.33 and 410 and 416-423 to 0.45-0.64. Divided by those, their film and tissue clipped."""

    FIXTURE = os.path.join(os.path.dirname(__file__), 'fixtures', 'rc3_1217_overlaps.npz')
    FILM = (388, 389, 408, 409, 425, 426)
    DRAGGED = (410, 416, 417, 418, 419, 420, 421, 422, 423, 424)

    @classmethod
    def setUpClass(cls):
        measurements, ids, centres = _measurements_from_fixture(cls.FIXTURE)
        cls.result = tile_gains.solve_tile_gains(measurements, ids, capture_order=ids, positions=centres)
        z = np.load(cls.FIXTURE)
        cls.before = {int(t): float(g) for t, g in zip(z['ids'], z['gains_1745'])}

    def test_the_film_tiles_and_the_dragged_tiles_stay_at_their_neighbours_level(self):
        gains = self.result.gains
        for tile in self.FILM + self.DRAGGED:
            self.assertTrue(0.9 < gains[tile] < 1.15, f"tile {tile}: {gains[tile]:.4g} (was {self.before[tile]:.3g})")

    def test_the_rest_of_the_section_is_unchanged(self):
        """Every other tile keeps its 1.7.45 gain (measured: all scaled by the same 0.99982, the median anchor) and the
        fit stays as tight. That includes
        tile 248 at 0.52: four overlaps on all four sides agree on it (0.51-0.59), as for a single dim exposure."""
        others = [t for t in self.before if t not in self.FILM + self.DRAGGED]
        change = max(abs(np.log(self.result.gains[t] / self.before[t])) for t in others)
        self.assertLess(change, 0.001)
        self.assertLess(self.result.residual_mad, 0.0013)  # 1.7.45: 0.00117


class TestShadingDrift(unittest.TestCase):
    """The illumination pattern drifts during the capture (RC2 224): one shading constant per direction misreads it."""

    FIXTURE = os.path.join(os.path.dirname(__file__), 'fixtures', 'rc2_224_overlaps.npz')
    ROWS, COLS = 24, 12  # 288 tiles, column-major capture: about three shading windows

    def drifting_section(self, last_tilt: float, drift_cols: int = 4):
        """Even gains; every tile is tilted top to bottom by -8%, and the tilt moves to ``last_tilt`` over the last
        ``drift_cols`` columns (an edge block captured last)."""
        placements, tiles = make_section(self.ROWS, self.COLS, lambda t, r, c: 1.0, seed=3)
        tilt = (np.mgrid[0:TILE, 0:TILE][0] - TILE / 2) / (TILE / 2)
        for t in tiles:
            k = min(1.0, max(0, t // self.ROWS - (self.COLS - drift_cols - 1)) / drift_cols)
            tiles[t] = tiles[t] * (1.0 + (-0.08 + (last_tilt + 0.08) * k) * tilt)
        return placements, tiles

    def test_drifting_shading_is_not_read_as_a_gain_ramp(self):
        """With one constant the last columns came out 0.45-2.25; the windowed shading keeps them even."""
        placements, tiles = self.drifting_section(0.04)
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=0.5, high=1e9)
        self.assertTrue(result.shading_by_window, "the drift was not detected")
        gains = np.array(list(result.gains.values()))
        self.assertTrue(0.9 < gains.min() and gains.max() < 1.1, f"{gains.min():.3f}..{gains.max():.3f}")

    def test_constant_shading_keeps_the_constant_solve(self):
        """A constant tilt is the ordinary case: one constant per direction, no windows, gains exactly even."""
        placements, tiles = self.drifting_section(-0.08)
        result = tile_gains.compute_tile_gains(placements, tiles.__getitem__, 1, low=0.5, high=1e9)
        self.assertEqual(result.shading_by_window, {})
        gains = np.array(list(result.gains.values()))
        self.assertLess(float(np.max(np.abs(np.log(gains)))), 0.01)

    def test_rc2_224_block_is_even(self):
        """RC2 224 (overlaps measured on the imported tiles): the last 300 tiles came out 0.31-2.5 over raw tiles whose
        brightness matches the rest of the section."""
        measurements, ids, centres = _measurements_from_fixture(self.FIXTURE)
        result = tile_gains.solve_tile_gains(measurements, ids, capture_order=ids, positions=centres)
        self.assertTrue(result.shading_by_window, "the drift was not detected")
        gains = np.array(list(result.gains.values()))
        self.assertTrue(0.75 < gains.min() and gains.max() < 1.25, f"{gains.min():.3f}..{gains.max():.3f}")

    def test_rc2_850_raw_run_away_that_recovers_is_caught(self):
        """RC2 850 (overlaps from its raw tiles, as ImportIDoc measures them): the solve's used overlaps fall from 2689
        to 2654 and recover to 2674 without converging, so the fall by the last iteration (15) is under 1% (27) but the
        fall below the most so far (35) is not. One constant left a lower-right edge ramp of 52 tiles over 1.4."""
        measurements, ids, centres = _measurements_from_fixture(
            os.path.join(os.path.dirname(__file__), 'fixtures', 'rc2_850_raw_overlaps.npz'))
        result = tile_gains.solve_tile_gains(measurements, ids, capture_order=ids, positions=centres)
        self.assertTrue(result.shading_by_window, "the drift was not detected")
        gains = np.array(list(result.gains.values()))
        self.assertTrue(0.8 < gains.min() and gains.max() < 1.65, f"{gains.min():.3f}..{gains.max():.3f}")
        self.assertLessEqual(int((gains > 1.4).sum()), 2)

    def test_gate_reads_the_fall_below_the_most_used(self):
        """The gate: not converged and a fall of 1% below the most used after the first reweighting, at any point."""
        self.assertTrue(tile_gains._shading_drift([2673, 2689, 2680, 2654, 2662, 2674], False, 2732))  # 850: 35 >= 27
        self.assertFalse(tile_gains._shading_drift([2673, 2689, 2680, 2654, 2662, 2674], True, 2732))  # converged
        self.assertFalse(tile_gains._shading_drift([1163, 1045, 1078, 1090, 1091], False, 1318))  # 22: recovers only
        self.assertFalse(tile_gains._shading_drift([2689, 2654], False, 2732))  # too few iterations


class TestStampGainPng(unittest.TestCase):

    def test_gain_goes_into_the_chunk_and_pixels_are_untouched(self):
        import json
        import os
        import tempfile

        from nornir_imageregistration import noise_crush
        from PIL import Image

        params = noise_crush.CrushParams(k=2.5, step=200, sigma=80.0, offset=0, bits=8, source_dtype='uint16')
        codes = (np.arange(64 * 64) % 251).reshape(64, 64).astype(np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, '000.png')
            noise_crush.save_crushed_png(path, codes, params)
            self.assertTrue(tile_gains.stamp_gain_png(path, 1.25))
            self.assertFalse(tile_gains.stamp_gain_png(path, 1.25))  # same gain: file untouched
            with Image.open(path) as im:
                values = json.loads(im.text[noise_crush.PNG_TEXT_KEY])
                pixels = np.asarray(im)
            np.testing.assert_array_equal(pixels, codes)
            self.assertAlmostEqual(values['gain'], 1.25)
            self.assertAlmostEqual(values['effective_step'], 160.0)
            self.assertAlmostEqual(values['effective_offset'], 80.0)
            self.assertEqual(noise_crush.read_crush_params(path), params)

    def test_unchanged_gain_reads_only_the_chunks_before_the_pixels(self):
        import os
        import tempfile

        from nornir_imageregistration import noise_crush

        import builtins
        from unittest import mock

        params = noise_crush.CrushParams(k=2.5, step=200, sigma=80.0, offset=0, bits=8, source_dtype='uint16')
        codes = np.random.default_rng(0).integers(0, 251, (512, 512)).astype(np.uint8)  # incompressible: ~256 KB PNG
        real_open = builtins.open
        bytes_read = []

        class CountingFile:
            def __init__(self, f):
                self._f = f

            def read(self, *args):
                data = self._f.read(*args)
                bytes_read.append(len(data))
                return data

            def __getattr__(self, name):
                return getattr(self._f, name)

            def __enter__(self):
                self._f.__enter__()
                return self

            def __exit__(self, *exc):
                return self._f.__exit__(*exc)

        def counting_open(file, mode='r', *args, **kwargs):
            f = real_open(file, mode, *args, **kwargs)
            return CountingFile(f) if 'b' in mode and 'r' in mode and str(file).endswith('.png') else f

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, '000.png')
            noise_crush.save_crushed_png(path, codes, params)
            self.assertTrue(tile_gains.stamp_gain_png(path, 1.25))
            size = os.path.getsize(path)
            self.assertGreater(size, 100_000)
            with mock.patch('builtins.open', counting_open):
                self.assertFalse(tile_gains.stamp_gain_png(path, 1.25))
            self.assertLess(sum(bytes_read), 4096, f'read {sum(bytes_read)} of {size} bytes to find the gain unchanged')

    def test_read_gain_returns_the_stamped_gain(self):
        import os
        import tempfile

        from nornir_imageregistration import noise_crush
        from PIL import Image

        params = noise_crush.CrushParams(k=2.5, step=200, sigma=80.0, offset=0, bits=8, source_dtype='uint16')
        codes = np.zeros((16, 16), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, '000.png')
            noise_crush.save_crushed_png(path, codes, params)
            self.assertIsNone(tile_gains.read_gain_png(path))  # crushed, not stamped yet
            tile_gains.stamp_gain_png(path, 0.9612345678)
            self.assertEqual(tile_gains.read_gain_png(path), 0.961235)  # the chunk holds 6 decimals
            plain = os.path.join(folder, 'plain.png')
            Image.fromarray(codes).save(plain)
            self.assertIsNone(tile_gains.read_gain_png(plain))  # legacy tile: no chunk
            self.assertFalse(tile_gains.stamp_gain_png(plain, 1.1))


class TestNeighbourPairsSearchReach(unittest.TestCase):
    """The x search window (the widest tile) finds exactly the pairs an all-pairs scan finds."""

    def test_matches_all_pairs_scan(self):
        rng = np.random.default_rng(20261230)
        for trial in range(20):
            placements = {}
            for t in range(40):
                h, w = rng.uniform(200, 1200, 2)
                placements[t] = TilePlacement(y=float(rng.uniform(0, 4000)), x=float(rng.uniform(0, 4000)),
                                              height=float(h), width=float(w))
            found = set(tile_gains.neighbour_pairs(placements))
            # Independent calculation: every pair on its own, so no search window is involved.
            brute = set()
            for (a, pa), (b, pb) in itertools.combinations(sorted(placements.items()), 2):
                brute.update(tile_gains.neighbour_pairs({a: pa, b: pb}))
            self.assertEqual(found, brute, f'trial {trial}')


if __name__ == '__main__':
    unittest.main()
