"""Within-tile shading: clipped mean of the tiles' block-mean reductions and a degree-2 surface (James, q001335)."""
from __future__ import annotations

import threading

import numpy as np
import pytest
from nornir_imageregistration import noise_crush, tile_shading

LEVEL = 22000.0  # counts, about RC3-v2 1103 at level 4
Q = 373.0  # RC3-v2 1103's crush quantum (its level-1 step; its level-4 tiles held level-1 codes), counts
SIZE = 256
TILES = 80
# A 1112-like vertical ramp (top about 0.96, bottom about 1.035 of the centre) with a slight horizontal bow.
RAMP = (1.0, 0.0, 0.0375, -0.004, 0.0, -0.0025)
FLAT = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _section(shade_terms, debris: bool, seed: int = 3, tiles: int = TILES, level: float = LEVEL):
    """Tiles of shaded tissue (pixel texture and noise, a gain each); some carry debris when ``debris``."""
    rng = np.random.default_rng(seed)
    shade = tile_shading.evaluate(shade_terms, SIZE, SIZE)
    gains = rng.uniform(0.85, 1.15, tiles)
    out = []
    for k in range(tiles):
        img = level * (1.0 + 0.1 * rng.standard_normal((SIZE, SIZE)))
        valid = np.ones((SIZE, SIZE), dtype=bool)
        if debris and k % 16 == 5:  # a large dark fragment over the top-left of the tile (RC3 1103 tile 806)
            yy, xx = np.mgrid[0:SIZE, 0:SIZE]
            img[yy + xx < SIZE * 0.7] = 5000.0
        if debris and k % 20 == 7:  # bright debris
            img[SIZE // 3:SIZE // 3 + SIZE // 4, SIZE // 2:SIZE // 2 + SIZE // 4] = 45000.0
        if k % 17 == 2:  # section edge: no-data codes
            valid[:, :SIZE // 4] = False
        img = img * shade * gains[k]
        img[~valid] = 0.0
        out.append((img.astype(np.float32), valid))
    return out, {k: float(g) for k, g in enumerate(gains)}


def _field(shade_terms, debris: bool, clip_sigmas: float = tile_shading.CLIP_SIGMAS, long_side: int = 64,
           level: float = LEVEL):
    tiles, gains = _section(shade_terms, debris, level=level)
    accumulator = tile_shading.ShadeAccumulator(range(len(tiles)), long_side=long_side)
    for k, (img, valid) in enumerate(tiles):
        accumulator.add(k, img, valid)
    return accumulator.field(gains, clip_sigmas=clip_sigmas)


def _max_quanta(field: tile_shading.ShadeField, terms) -> float:
    """Largest difference, in quanta at the field's level, between its normalized surface and the true one."""
    truth = tile_shading.evaluate(terms, 256, 256)
    truth /= tile_shading.evaluate(terms, tile_shading.EVAL_SIZE, tile_shading.EVAL_SIZE).mean()
    return float(np.abs(tile_shading.evaluate(field.coefficients, 256, 256) - truth).max() * field.level / Q)


def test_ramp_with_debris_is_fitted_within_a_tenth_of_a_quantum_and_the_debris_is_clipped(monkeypatch):
    field = _field(RAMP, debris=True)
    assert field is not None
    assert _max_quanta(field, RAMP) < 0.1
    assert field.rejected_fraction > 0.005  # the fragments and the bright debris
    assert field.flagged(Q)
    assert field.ratios['top'] == pytest.approx(0.9621, abs=0.002)
    assert field.ratios['bottom'] == pytest.approx(1.0334, abs=0.002)
    # Without the clip (and with every tile in the fit) the fragments pull the top-left down by much more than a
    # tenth of a quantum.
    monkeypatch.setattr(tile_shading.mixed_tiles, '__defaults__', (float('inf'),))
    unclipped = _field(RAMP, debris=True, clip_sigmas=1e9)
    assert _max_quanta(unclipped, RAMP) > 0.5


def _rc3_profile(top: float, bottom: float) -> tuple[float, ...]:
    """A vertical degree-2 profile whose 5% top and bottom boxes read ``top`` and ``bottom`` of the centre box."""
    a = (bottom - top) / 1.9  # box centres sit at y = -0.95 and +0.95
    b = ((top + bottom) / 2.0 - 1.0) / 0.9025
    return (1.0, 0.0, a, 0.0, 0.0, b)


# RC3-v2's degree-2 measurements (q001335, level-4 tiles, q = 373 counts): top / bottom vs centre, range in quanta.
RC3_SECTIONS = {1103: (0.973, 1.024, 3.8, True), 1112: (0.960, 1.035, 5.6, True),
                1148: (1.003, 0.994, 1.0, True)}


@pytest.mark.parametrize('section', sorted(RC3_SECTIONS))
def test_rc3_measurements_are_reproduced(section: int):
    """
    Sections built from RC3's numbers: their ratios within 0.002, their range within 0.1 q, and the flag rule (James,
    2026-12-10). 1148's 1.0 q lies 0.62 q below its mean at the bottom: a corrected uniform tile takes two codes.
    """
    top, bottom, range_q, expected = RC3_SECTIONS[section]
    terms = _rc3_profile(top, bottom)
    surface = tile_shading.evaluate(terms, tile_shading.EVAL_SIZE, tile_shading.EVAL_SIZE)
    level = range_q * Q / float(surface.max() - surface.min()) * float(surface.mean())
    field = _field(terms, debris=True, level=level)
    assert field is not None
    assert field.ratios['top'] == pytest.approx(top, abs=0.002)
    assert field.ratios['bottom'] == pytest.approx(bottom, abs=0.002)
    assert field.range_quanta(Q) == pytest.approx(range_q, abs=0.1)
    assert field.flagged(Q) == expected


def test_the_reduction_resolution_matches_per_pixel_clipping():
    """RC3 clipped each pixel at downsample 4; the 64-px reduction here lands on the same ratios (q001335)."""
    tiles, gains = _section(RAMP, debris=True, tiles=60)
    reduced = tile_shading.ShadeAccumulator(range(len(tiles)), long_side=64)
    full = tile_shading.ShadeAccumulator(range(len(tiles)), long_side=SIZE)
    for k, (img, valid) in enumerate(tiles):
        reduced.add(k, img, valid)
        full.add(k, img, valid)
    a, b = reduced.field(gains), full.field(gains)
    assert a is not None and b is not None
    assert a.reduced_shape == (64, 64) and b.reduced_shape == (SIZE, SIZE)
    for name in tile_shading.BOXES:
        assert a.ratios[name] == pytest.approx(b.ratios[name], abs=0.002)


def test_a_clean_section_is_not_flagged():
    field = _field(FLAT, debris=True)
    assert field is not None
    assert field.range_quanta(Q) < 0.5
    assert not field.flagged(Q)


def test_too_few_tiles_measure_nothing():
    tiles, gains = _section(RAMP, debris=False, tiles=tile_shading.MIN_TILES - 1)
    accumulator = tile_shading.ShadeAccumulator(range(len(tiles)), long_side=64)
    for k, (img, valid) in enumerate(tiles):
        accumulator.add(k, img, valid)
    assert accumulator.field(gains) is None


def test_gains_are_divided_out():
    """A dim tile is dim everywhere: divided by its gain it is tissue like the others, not an outlier."""
    tiles, gains = _section(RAMP, debris=False)
    dim = 10
    tiles[dim] = (tiles[dim][0] * np.float32(0.3), tiles[dim][1])
    gains[dim] *= 0.3
    accumulator = tile_shading.ShadeAccumulator(range(len(tiles)), long_side=64)
    for k, (img, valid) in enumerate(tiles):
        accumulator.add(k, img, valid)
    with_gains = accumulator.field(gains)
    without = accumulator.field({})
    assert with_gains is not None and without is not None
    assert with_gains.rejected_fraction < 0.02  # about the Gaussian tails beyond 2.5 sigma (1.2%)
    assert _max_quanta(with_gains, RAMP) < 0.1
    assert _max_quanta(without, RAMP) > _max_quanta(with_gains, RAMP)


def test_reductions_from_reader_threads_fill_their_own_slots():
    tiles, gains = _section(RAMP, debris=False)
    serial = tile_shading.ShadeAccumulator(range(len(tiles)), long_side=64)
    threaded = tile_shading.ShadeAccumulator(range(len(tiles)), long_side=64)
    for k, (img, valid) in enumerate(tiles):
        serial.add(k, img, valid)
    workers = [threading.Thread(target=threaded.add, args=(k, img, valid)) for k, (img, valid) in enumerate(tiles)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert serial.field(gains) == threaded.field(gains)


def test_a_tile_of_another_shape_is_left_out():
    accumulator = tile_shading.ShadeAccumulator([1, 2], long_side=16)
    accumulator.add(1, np.ones((32, 32), np.float32), np.ones((32, 32), bool))
    accumulator.add(2, np.ones((16, 32), np.float32), np.ones((16, 32), bool))
    assert accumulator.skipped == [2]


def test_block_reduce_leaves_no_data_out_of_the_mean():
    values = np.array([[10.0, 0.0], [30.0, 50.0]], dtype=np.float32)
    valid = np.array([[True, False], [True, True]])
    means, counts = tile_shading.block_reduce(values, valid, (1, 1))
    assert counts[0, 0] == 3
    assert means[0, 0] == pytest.approx(30.0)


def test_memory_bound_shrinks_the_reduction():
    assert tile_shading.reduced_shape(4096, 4096, 853) == (256, 256)
    small = tile_shading.reduced_shape(4096, 4096, 20000)
    assert small[0] < 256 and 20000 * small[0] * small[1] * 6 <= tile_shading.MAX_REDUCTION_BYTES
    assert tile_shading.reduced_shape(100, 50, 10) == (100, 50)


def test_field_round_trips_through_json_form():
    field = _field(RAMP, debris=False)
    assert field is not None
    assert tile_shading.ShadeField.from_dict(field.to_dict()) == field
    text = field.coefficients_text()
    assert tile_shading.max_difference(tile_shading.parse_coefficients(text), field.coefficients) < 1e-5


# RC3-v2's crush tables (2026-12-10, read from the filters and their level-4 tiles): section -> (sigma, level-1
# CrushStep, level-4 chunk step, level-4 chunk offset); k = 2.5 everywhere. 1062 and 1160 were re-imported under the
# level rule (their level-4 chunks hold about k * sigma / 4); 1102, 1112 and 1148 were built before it (their level-4
# chunks hold the level-1 step, as in RC3's round-3 measurements the 2 q threshold was set from).
RC3_CRUSH = {1062: (131.61712002750733, 329, 82.26070001719208, 5428.5),
             1102: (155.62572877509388, 389, 389, 0),
             1112: (158.04191913142463, 395, 395, 0),
             1148: (243.97492558099393, 610, 610, 0),
             1160: (161.16524211664367, 403, 100.72827632290229, 13903.5)}


@pytest.mark.parametrize('section', sorted(RC3_CRUSH))
def test_the_quantum_is_the_level_1_step_from_any_level(section: int):
    """The filter's params and a level-4 tile's chunk give the same quantum, before and after the level rule."""
    sigma, step, chunk_step, chunk_offset = RC3_CRUSH[section]
    level_1 = noise_crush.CrushParams(k=2.5, step=step, sigma=sigma, offset=0, bits=8, source_dtype='uint16')
    level_4 = noise_crush.CrushParams(k=2.5, step=chunk_step, sigma=sigma, offset=chunk_offset, bits=8,
                                      source_dtype='uint16')
    assert noise_crush.shading_quantum(level_1) == step
    assert noise_crush.shading_quantum(level_4) == step
    assert noise_crush.shading_quantum(None) is None


def test_the_level_rule_step_is_a_quarter_of_the_quantum_at_level_4():
    """Why 1112 read 22.17 q: the level rule's level-4 step (98.8 counts) is a quarter of the quantum (395)."""
    sigma, step, _, _ = RC3_CRUSH[1112]
    params = noise_crush.CrushParams(k=2.5, step=step, sigma=sigma, offset=0, bits=8, source_dtype='uint16')
    histogram = np.zeros(params.max_code + 1)
    histogram[20:80] = 1000
    rule_step = noise_crush.level_params(params, histogram, 4).step
    assert rule_step == pytest.approx(98.78, abs=0.01)
    quantum = noise_crush.shading_quantum(params)
    assert quantum is not None and quantum == step
    assert 22.17 * rule_step / quantum == pytest.approx(5.54, abs=0.01)


# The flag rule (James, 2026-12-10): correct whenever the correction of a uniform tile at the section's mean code takes
# more than one code value over the tile.

def test_field_extremes_are_those_of_the_closed_tile():
    rng = np.random.default_rng(5)
    t = np.linspace(-1.0, 1.0, 301)
    y, x = np.meshgrid(t, t, indexing='ij')
    for _ in range(40):
        c = np.r_[1.0, rng.normal(0.0, 0.05, 5)]
        surface = np.sum([ci * x ** i * y ** j for ci, (i, j) in zip(c, tile_shading.TERMS)], axis=0)
        low, high = tile_shading.field_extremes(c)
        assert low <= surface.min() + 1e-12 and high >= surface.max() - 1e-12
        assert surface.min() - low < 1e-4 and high - surface.max() < 1e-4


def test_one_corrected_code_is_not_flagged_two_are():
    """A vertical ramp at mean code 100.3: 0.4% each way stays at code 100; 0.6% each way reaches code 101."""
    one = (1.0, 0.0, 0.004, 0.0, 0.0, 0.0)
    two = (1.0, 0.0, 0.006, 0.0, 0.0, 0.0)
    assert tile_shading.corrected_codes(one, 100.3) == (100, 100)
    assert not tile_shading.flagged(one, 100.3)
    assert tile_shading.corrected_codes(two, 100.3) == (99, 101)
    assert tile_shading.flagged(two, 100.3)
    assert not tile_shading.flagged(FLAT, 100.3)
    # The uniform tile holds the code the crush writes (floor), whatever the fraction of the mean.
    assert tile_shading.corrected_codes(one, 100.99) == (100, 100)


def test_flag_matches_the_corrected_tile_pixel_by_pixel():
    """The extremes decide it: the same answer as correcting a uniform tile's pixels and counting the codes."""
    rng = np.random.default_rng(9)
    size = 512
    flags = 0
    for k in range(60):
        c = np.r_[1.0, rng.normal(0.0, 0.0015, 5)]
        mean_code = float(rng.uniform(20.0, 200.0))
        offset = (0.0, -300.0)[k % 2]
        quantum = 100.0
        half = tile_shading.code_half(quantum, offset)
        code = np.floor(mean_code)
        # Counts of the uniform tile's code (noise_crush.uncrush), divided by the field, re-crushed (floor).
        counts = code * quantum + quantum / 2.0 + offset
        corrected = np.floor((counts / tile_shading.evaluate(c, size, size) - offset) / quantum)
        low, high = tile_shading.corrected_codes(c, mean_code, half)
        assert low <= int(corrected.min()) and int(corrected.max()) <= high
        assert (np.unique(corrected).size > 1) == (low != high)
        flags += low != high
    assert 10 < flags < 50  # both outcomes are exercised


def test_shade_field_judges_its_recorded_values():
    field = _field(RAMP, debris=False)
    assert field is not None
    mean_code = field.mean_code(Q)
    assert mean_code == pytest.approx(field.level / Q, abs=1e-3)
    assert field.flagged(Q) == tile_shading.flagged(tile_shading.parse_coefficients(field.coefficients_text()),
                                                    mean_code)
    assert 'flagged yes' in field.describe(Q)
    assert 'not flagged' in field.describe(None)


def test_a_field_that_is_not_positive_is_refused():
    with pytest.raises(ValueError):
        tile_shading.corrected_codes((0.1, 0.0, 0.5, 0.0, 0.0, 0.0), 100.0)


def _section_with_resin_edge(shade_terms, edge_tiles: int, empty_tiles: int, seed: int = 5):
    """
    Shaded tissue tiles; ``edge_tiles`` hold bright resin past the same diagonal, ``empty_tiles`` are all resin
    (RC2-v2 0011: 18 edge and 42 empty of 183). The empty tiles widen each pixel's spread, so the clip keeps the edge
    tiles' resin.
    """
    tiles, gains = _section(shade_terms, debris=False, seed=seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    resin = (xx - yy) > SIZE * 0.2  # upper right of every edge tile, as along a diagonal tissue boundary
    shade = tile_shading.evaluate(shade_terms, SIZE, SIZE)
    for k in range(edge_tiles):
        img, valid = tiles[k]
        img = img.copy()
        img[resin & valid] = (2.6 * LEVEL * shade * gains[k])[resin & valid]
        tiles[k] = (img, valid)
    for k in range(edge_tiles, edge_tiles + empty_tiles):
        _img, valid = tiles[k]
        tiles[k] = ((2.6 * LEVEL * shade * gains[k] * valid).astype(np.float32), valid)
    return tiles, gains


def _field_of(tiles, gains, **kwargs):
    accumulator = tile_shading.ShadeAccumulator(range(len(tiles)), long_side=64)
    for k, (img, valid) in enumerate(tiles):
        accumulator.add(k, img, valid)
    return accumulator.field(gains, **kwargs)


@pytest.mark.parametrize('terms', [FLAT, RAMP], ids=['flat', 'ramp'])
def test_tiles_across_a_tissue_resin_edge_do_not_shape_the_field(terms, monkeypatch):
    """RC2-v2 0011 (2026-12-14): 18-21 of 183 tiles straddle the tissue/resin boundary and printed a 6 q ramp."""
    tiles, gains = _section_with_resin_edge(terms, edge_tiles=8, empty_tiles=18)
    field = _field_of(tiles, gains)
    assert field is not None
    assert field.mixed_tiles == 8
    assert field.tiles == TILES - 8
    assert _max_quanta(field, terms) < 0.1
    # Before (every tile in the fit): the edge tiles' shared orientation is fitted as shading.
    monkeypatch.setattr(tile_shading.mixed_tiles, '__defaults__', (float('inf'),))
    before = _field_of(tiles, gains)
    assert before is not None and before.mixed_tiles == 0
    assert _max_quanta(before, terms) > 1.0


def test_a_shaded_section_leaves_no_tile_out():
    """Real shading is in every tile: it raises the median tile's range, so no tile stands out."""
    field = _field(RAMP, debris=False)
    assert field is not None and field.mixed_tiles == 0
