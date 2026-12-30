"""Known-answer tests of the per-tile brightness and shading solve (``section_brightness``)."""
import dataclasses

import numpy as np
import pytest
from nornir_imageregistration import section_brightness, tile_gains, tile_shading
from numpy.typing import NDArray

FACTOR = 32
SIDE = section_brightness.REDUCED_LONG_SIDE
#: Tiles overlap by an eighth, like the RC2 and RC3 captures (about 10%).
STEP = SIDE * 7 // 8
TISSUE_COUNTS = 4000.0
RESIN_COUNTS = 6000.0
#: Relative noise of a reduced pixel (a mean of 32 x 32): counting noise and stage error differ between two captures.
NOISE = 0.01
#: Relative error left in tissue. The method reached 0.3 to 2.3% on simulated drift over real tissue (2026-12-27).
TOLERANCE = 0.02


@dataclasses.dataclass
class Capture:
    """A simulated section: tiles as captured, where they lie, and the light each one got."""
    tiles: dict[int, NDArray]
    placements: dict[int, tile_gains.TilePlacement]
    light: NDArray  # tile, row, column
    tissue: NDArray  # which pixels are tissue


def capture(columns: int = 14, rows: int = 14, beam: NDArray | None = None, tilt: NDArray | None = None,
            resin_columns: tuple[int, int] | None = None, seed: int = 0) -> Capture:
    """Tissue with flat average brightness, captured column by column with a known beam and shading per tile."""
    rng = np.random.default_rng(seed)
    n = columns * rows
    shape = (rows * STEP + SIDE, columns * STEP + SIDE)
    scene = TISSUE_COUNTS * np.exp(rng.normal(0, 0.06, shape))
    tissue = np.ones(shape, dtype=bool)
    if resin_columns is not None:
        a, b = (c * STEP for c in resin_columns)
        scene[:, a:b] = RESIN_COUNTS * np.exp(rng.normal(0, 0.002, (shape[0], b - a)))
        tissue[:, a:b] = False
    beam = np.ones(n) if beam is None else beam
    tilt = np.zeros(n) if tilt is None else tilt
    tiles, placements, light, kinds = {}, {}, [], []
    for t in range(n):
        column, row = divmod(t, rows)
        row = row if column % 2 == 0 else rows - 1 - row  # up one column, down the next
        y, x = row * STEP, column * STEP
        field = tile_shading.evaluate((1, tilt[t], tilt[t] / 2, 0, 0, 0), SIDE, SIDE) * beam[t]
        window = slice(y, y + SIDE), slice(x, x + SIDE)
        tiles[t] = (scene[window] * field * rng.normal(1, NOISE, (SIDE, SIDE))).astype(np.float32)
        placements[t] = tile_gains.TilePlacement(y * FACTOR, x * FACTOR, SIDE * FACTOR, SIDE * FACTOR)
        light.append(field)
        kinds.append(tissue[window])
    return Capture(tiles, placements, np.stack(light), np.stack(kinds))


def unevenness(c: Capture, result: section_brightness.BrightnessSolution) -> float:
    """95th percentile of how far the light left in the tissue is from uniform."""
    correction = np.stack([result.gains[t] * tile_shading.evaluate(result.shading[t], SIDE, SIDE) for t in c.tiles])
    left = (c.light / correction)[c.tissue]
    return float(np.percentile(np.abs(left / np.median(left) - 1), 95))


def drift(n: int) -> NDArray:
    """A beam that warms up over the capture: 0.8 to 1, fast at first."""
    return 1 - 0.2 * np.exp(-3 * np.arange(n) / n)


class TestKnownAnswers:
    """The light put into the tiles is taken out again."""

    def test_even_section_is_left_even(self) -> None:
        c = capture()
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.accepted
        assert unevenness(c, result) < TOLERANCE

    def test_beam_warm_up(self) -> None:
        c = capture(beam=drift(196))
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.accepted
        assert unevenness(c, result) < TOLERANCE

    def test_random_exposures(self) -> None:
        c = capture(beam=np.random.default_rng(3).uniform(0.25, 1.0, 196))
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.accepted
        assert unevenness(c, result) < TOLERANCE

    @pytest.mark.parametrize('dim', [0.1, 0.3, 0.5, 0.8])
    def test_a_few_dim_exposures(self, dim: float) -> None:
        """A tile far darker than its neighbours is a dim exposure, not a tear."""
        beam = np.ones(196)
        beam[[60, 100, 101, 150]] = dim
        c = capture(beam=beam)
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.accepted
        for t in (60, 100, 101, 150):
            assert result.gains[t] == pytest.approx(dim, rel=TOLERANCE)

    def test_shading_that_drifts_while_the_beam_warms_up(self) -> None:
        n = 14 * 28
        c = capture(columns=28, beam=drift(n), tilt=np.linspace(0.08, -0.04, n))
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.accepted
        assert unevenness(c, result) < TOLERANCE

    def test_solve_does_not_depend_on_tile_numbers(self) -> None:
        c = capture(beam=drift(196))
        moved = section_brightness.solve({t + 500: a for t, a in c.tiles.items()},
                                         {t + 500: p for t, p in c.placements.items()}, FACTOR)
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert [moved.gains[t + 500] for t in c.tiles] == [result.gains[t] for t in c.tiles]


class TestStrongestTile:
    """Dimmer tiles are scaled up to the tile with the strongest signal."""

    def test_strongest_tile_is_not_scaled_down(self) -> None:
        beam = np.full(196, 43 / 95)
        beam[100] = 1.0  # James's example: one tile with 95 grey levels among tiles with 43
        c = capture(beam=beam)
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.gains[100] <= 1 + TOLERANCE
        assert np.median(list(result.gains.values())) == pytest.approx(43 / 95, rel=TOLERANCE)


class TestAreasWithoutTissue:
    """Tears and bare resin do not disturb the tissue beside them, and stay as even as they were."""

    def test_resin_lake(self) -> None:
        c = capture(beam=drift(196), resin_columns=(5, 9))
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.accepted
        assert unevenness(c, result) < TOLERANCE

    def test_blank_tiles_follow_their_neighbours(self) -> None:
        c = capture(beam=drift(196))
        blank = 90
        c.tiles[blank] = np.full_like(c.tiles[blank], np.nan)
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert blank in result.unmeasured
        assert result.gains[blank] == pytest.approx(np.mean([result.gains[blank - 1], result.gains[blank + 1]]), rel=TOLERANCE)

    def test_black_tear_does_not_pull_its_neighbours(self) -> None:
        c = capture(beam=drift(196))
        for t in range(6 * 14 + 4, 6 * 14 + 10):  # a displaced black band down one column of tiles
            c.tiles[t][:, 40 + (t % 3) * 4:110] = 0.1 * TISSUE_COUNTS  # the light of the band does not follow the beam
            c.tissue[t, :, 40:110] = False
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.accepted
        assert unevenness(c, result) < TOLERANCE


class TestBlankMasks:
    """The solve returns each tile's areas without tissue, which the import leaves out of the display range."""

    def test_resin_is_blank_and_tissue_is_not(self) -> None:
        c = capture(beam=drift(196), resin_columns=(5, 9))
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert set(result.blank) == set(c.tiles)
        blank = np.stack([result.blank[t] for t in c.tiles])
        assert blank.shape == c.tissue.shape
        # Bare resin is found; the mask's margin (FLAT_WINDOW, and a wider one for resin) reaches into tissue beside it.
        assert blank[~c.tissue].mean() > 0.95
        assert blank[c.tissue].mean() < 0.2

    def test_tissue_only_section_has_little_blank(self) -> None:
        c = capture(beam=drift(196))
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert np.mean([result.blank[t].mean() for t in c.tiles]) < 0.01

    def test_masks_come_back_when_the_solve_is_not_used(self) -> None:
        c = capture(columns=2, rows=1)
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert set(result.blank) == set(c.tiles)


class TestFilmThatMovedDuringTheCapture:
    """The next column of tiles shows another place than its overlap with the last one says."""

    @staticmethod
    def _tear(c: Capture, below: NDArray, moved_from: int = 7, rows: int = 14) -> NDArray:
        """From a column on, put ``below`` under a black gap that runs across the tiles. Returns the untouched tiles."""
        untouched = np.ones(len(c.tiles), dtype=bool)
        for t, p in c.placements.items():
            x, y = round(p.x / FACTOR), round(p.y / FACTOR)
            if x < moved_from * STEP:
                continue
            yy, xx = np.mgrid[y:y + SIDE, x:x + SIDE]
            edge = rows * STEP * 0.7 - (xx - moved_from * STEP) * 0.6
            piece, gap = yy > edge, (yy > edge) & (yy < edge + SIDE / 2)
            other = below[y:y + SIDE, x:x + SIDE] * c.light[t]
            c.tiles[t] = np.where(gap, 0.08 * TISSUE_COUNTS, np.where(piece, other, c.tiles[t])).astype(np.float32)
            c.tissue[t] &= ~piece
            untouched[t] = not piece.any()
        return untouched

    @pytest.mark.parametrize('level', [0.25, 0.6, 3.0])
    def test_other_content_does_not_pull_its_neighbours(self, level: float) -> None:
        """RC2 1132: dark film beyond a tear, with no true overlap to the tiles captured before the film moved."""
        c = capture(beam=drift(196))
        rng = np.random.default_rng(5)
        self._tear(c, TISSUE_COUNTS * level * np.exp(rng.normal(0, 0.06, (14 * STEP + SIDE, 14 * STEP + SIDE))))
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.accepted
        assert unevenness(c, result) < TOLERANCE

    def test_exposure_change_is_corrected_although_the_film_drifted(self) -> None:
        """RC3 360: the overlaps do not match, but show like tissue, and the tiles beyond were exposed dimmer."""
        beam = np.ones(196)
        beam[7 * 14:] = 0.7
        c, elsewhere = capture(beam=beam), capture(beam=beam, seed=9)
        for t in range(7 * 14, 196):
            c.tiles[t] = elsewhere.tiles[t]
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.accepted
        assert unevenness(c, result) < TOLERANCE


class TestSmallAndOddInputs:
    """Sections the solve cannot measure are left as captured."""

    @pytest.mark.parametrize('count', [0, 1])
    def test_too_few_tiles(self, count: int) -> None:
        c = capture(columns=1, rows=max(count, 1))
        tiles = dict(list(c.tiles.items())[:count])
        result = section_brightness.solve(tiles, c.placements, FACTOR)
        assert result.gains == dict.fromkeys(tiles, 1.0)
        assert result.accepted

    @pytest.mark.parametrize('columns, rows', [(1, 5), (5, 1), (2, 2), (3, 3)])
    def test_small_sections_are_evened(self, columns: int, rows: int) -> None:
        beam = np.linspace(0.8, 1.0, columns * rows)
        c = capture(columns, rows, beam=beam)
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        before = section_brightness.BrightnessSolution(
            dict.fromkeys(c.tiles, 1.0), dict.fromkeys(c.tiles, (1.0, 0, 0, 0, 0, 0)), (0, 0), (0, 0), 0, 0, (), True)
        assert np.isfinite(list(result.gains.values())).all()
        assert unevenness(c, result) <= unevenness(c, before) + TOLERANCE

    def test_section_without_any_data(self) -> None:
        c = capture(3, 3)
        result = section_brightness.solve({t: np.full_like(a, np.nan) for t, a in c.tiles.items()}, c.placements, FACTOR)
        assert set(result.gains.values()) == {1.0}

    def test_tile_of_another_shape_is_not_measured(self) -> None:
        c = capture(3, 3)
        c.tiles[4] = c.tiles[4][:-1]
        result = section_brightness.solve(c.tiles, c.placements, FACTOR)
        assert result.gains[4] == 1.0
        assert 4 in result.unmeasured


class TestReduceTile:
    """Block means over the pixels with data."""

    def test_block_means(self) -> None:
        tile = np.arange(1, 17, dtype=np.uint16).reshape(4, 4)
        expected = [[tile[:2, :2].mean(), tile[:2, 2:].mean()], [tile[2:, :2].mean(), tile[2:, 2:].mean()]]
        np.testing.assert_allclose(section_brightness.reduce_tile(tile, 2), expected)

    def test_clipped_and_empty_pixels_are_left_out(self) -> None:
        clip = np.iinfo(np.uint16).max
        tile = np.array([[10, clip, clip, clip], [0, 30, clip, clip]], dtype=np.uint16)
        reduced = section_brightness.reduce_tile(tile, 2, clip)
        assert reduced[0, 0] == 20  # the mean of 10 and 30
        assert np.isnan(reduced[0, 1])


def test_divide_by_field_matches_evaluate() -> None:
    """The row-by-row division the crush uses equals dividing by the evaluated surface."""
    coefficients = (1.0, 0.05, -0.03, 0.02, 0.01, -0.04)
    tile = np.full((37, 53), 1000, dtype=np.float32)
    expected = tile / tile_shading.evaluate(coefficients, *tile.shape)
    tile_shading.divide_by_field(tile, coefficients)
    np.testing.assert_allclose(tile, expected, rtol=4 * np.finfo(np.float32).eps)
