"""Per-level 8-bit steps for the coarser levels of crushed sections (noise_crush.level_params; James, 2026-12-03).

Every coarser level used to be resampled from the level above and rounded back to the level-1 step (``k * sigma``).
Averaging removes the noise that dithered those codes, so low-contrast tissue kept a handful of values at ds16-64.
Each level now has its own step, ``max(k * sigma / ds, (hi - lo) / 255)`` with ``lo``/``hi`` the counts of the level-1
histogram's p0.1/p99.9 codes, and is shrunk from the level above in counts.
"""
import hashlib
import json
import os
import tempfile
import unittest

import nornir_imageregistration
import numpy as np
from nornir_imageregistration import noise_crush, tileset_functions
from nornir_imageregistration.noise_crush import CrushParams
from PIL import Image

_PARAMS = CrushParams(k=2.5, step=100, sigma=40.0, offset=0, bits=8, source_dtype='uint16')


def _histogram() -> np.ndarray:
    counts = np.zeros(256, dtype=np.int64)
    counts[0] = 10 ** 6  # empty section edge: left out
    counts[40] = 1  # below p0.1
    counts[48:58] = 1000
    counts[70] = 1  # above p99.9
    counts[255] = 10 ** 6  # clipped high: left out
    return counts


def _sha(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def _low_contrast_section(size: int = 2048, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Counts of a synthetic section whose tissue spans 17 sigma (a ramp across x, a ripple down y), plus noise.

    Returns the level-1 codes and their histogram.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    tissue = 5000.0 + 17.0 * _PARAMS.sigma * (x / size + 0.1 * np.sin(2 * np.pi * y / 300.0))
    counts = tissue + rng.normal(0.0, _PARAMS.sigma, size=tissue.shape)
    codes = noise_crush.crush(np.clip(counts, 0, 65535).astype(np.uint16), _PARAMS)
    return codes, np.bincount(codes.ravel(), minlength=256)


class TestLevelParams(unittest.TestCase):

    def test_level_one_is_the_section_params(self):
        self.assertIs(noise_crush.level_params(_PARAMS, _histogram(), 1), _PARAMS)

    def test_range_leaves_out_clipped_codes(self):
        self.assertEqual(noise_crush.level_code_range(_PARAMS, _histogram()), (48, 57))

    def test_noise_limited_step(self):
        params = noise_crush.level_params(_PARAMS, _histogram(), 4)
        self.assertEqual(params.offset, 48.5 * 100)  # counts at the p0.1 code's bin centre
        self.assertEqual(params.step, 2.5 * 40.0 / 4)  # k * sigma / ds: 25 > (5750 - 4850) / 255
        self.assertEqual(params.bits, 8)
        self.assertIsInstance(params.step, float)
        self.assertIsInstance(params.offset, float)

    def test_range_limited_step(self):
        params = noise_crush.level_params(_PARAMS, _histogram(), 64)
        self.assertAlmostEqual(params.step, (57.5 * 100 - 48.5 * 100) / 255)  # > k * sigma / 64 = 1.56
        self.assertEqual(params.offset, 4850.0)

    def test_wide_level_one_still_gets_8_bits(self):
        wide = CrushParams(k=2.5, step=10, sigma=4.0, offset=0, bits=12, source_dtype='uint16')
        counts = np.zeros(wide.max_code + 1, dtype=np.int64)
        counts[100:3000] = 10
        params = noise_crush.level_params(wide, counts, 2)
        self.assertEqual((params.bits, params.max_code, params.storage_dtype), (8, 255, np.dtype(np.uint8)))
        (low, high) = noise_crush.level_code_range(wide, counts)
        self.assertEqual((low, high), (102, 2997))  # p0.1 and p99.9 of 100..2999
        self.assertAlmostEqual(params.step, (high - low) * 10 / 255)
        self.assertEqual(params.offset, 1025.0)

    def test_empty_histogram_raises(self):
        counts = np.zeros(256, dtype=np.int64)
        counts[0] = counts[255] = 5
        with self.assertRaises(ValueError):
            noise_crush.level_params(_PARAMS, counts, 2)

    def test_bin_centres_round_trip(self):
        params = noise_crush.level_params(_PARAMS, _histogram(), 16)
        codes = np.arange(256, dtype=np.uint8)
        np.testing.assert_array_equal(noise_crush.quantize_counts(noise_crush.uncrush(codes, params), params), codes)

    def test_convert_codes_is_the_same_counts(self):
        params = noise_crush.level_params(_PARAMS, _histogram(), 16)
        level_code = noise_crush.convert_codes(52.0, _PARAMS, params)
        self.assertAlmostEqual((level_code + 0.5) * params.step + params.offset, 52.5 * 100)
        self.assertAlmostEqual(noise_crush.convert_codes(level_code, params, _PARAMS), 52.0)

    def test_chunk_keeps_gain_and_recomputes_effective_step(self):
        params = noise_crush.level_params(_PARAMS, _histogram(), 4)
        source = json.dumps({**json.loads(_PARAMS.to_json()), 'gain': 0.8, 'effective_step': 125.0,
                             'effective_offset': 62.5})
        values = json.loads(noise_crush.level_chunk_text(source, params))
        self.assertEqual((values['step'], values['offset'], values['bits'], values['gain']),
                         (params.step, params.offset, 8, 0.8))
        self.assertAlmostEqual(values['effective_step'], params.step / 0.8)
        self.assertAlmostEqual(values['effective_offset'], (params.step / 2 + params.offset) / 0.8)
        self.assertEqual(CrushParams.from_json(json.dumps(values)), params)


class TestPyramidLevels(unittest.TestCase):
    """A low-contrast section through a pyramid: legacy Shrink (codes copied) against the level rule."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.codes, self.histogram = _low_contrast_section()
        self.level1 = os.path.join(self.dir, '001.png')
        noise_crush.save_crushed_png(self.level1, self.codes, _PARAMS)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self, rule: bool) -> dict[int, np.ndarray]:
        """Levels 2-64, each shrunk from the one above; returns the codes of each level."""
        out: dict[int, np.ndarray] = {}
        source = self.level1
        for ds in (2, 4, 8, 16, 32, 64):
            target = os.path.join(self.dir, f'{"rule" if rule else "legacy"}_{ds:03d}.png')
            if rule:
                noise_crush.shrink_crushed_file(source, target, 0.5, _PARAMS,
                                                noise_crush.level_params(_PARAMS, self.histogram, ds))
            else:
                nornir_imageregistration.Shrink(source, target, 0.5)
            with Image.open(target) as im:
                out[ds] = np.asarray(im)
            source = target
        return out

    def test_coarse_levels_keep_many_values(self):
        before = self._build(rule=False)
        after = self._build(rule=True)
        distinct = {ds: (len(np.unique(before[ds][4:-4, 4:-4])), len(np.unique(after[ds][4:-4, 4:-4])))
                    for ds in (16, 64)}
        print(f"distinct tissue values (legacy, level rule): {distinct}")
        for ds in (16, 64):
            self.assertLessEqual(distinct[ds][0], 12)
            self.assertGreaterEqual(distinct[ds][1], 30)
        self.assertGreaterEqual(distinct[16][1], 100)

    def test_levels_hold_the_counts(self):
        after = self._build(rule=True)
        params = noise_crush.level_params(_PARAMS, self.histogram, 16)
        level_counts = noise_crush.uncrush(after[16], params, dtype=np.float64)[8:-8, 8:-8]
        with Image.open(self.level1) as im:
            full = noise_crush.uncrush(np.asarray(im), _PARAMS, dtype=np.float64)
        expected = full.reshape(128, 16, 128, 16).mean(axis=(1, 3))[8:-8, 8:-8]
        # Within one level step plus the level-1 quantization noise left after averaging 256 pixels.
        self.assertLess(float(np.abs(level_counts - expected).mean()), params.step + _PARAMS.step / 16)

    def test_chunk_carries_the_level_params(self):
        self._build(rule=True)
        for ds in (2, 64):
            held = noise_crush.read_crush_params(os.path.join(self.dir, f'rule_{ds:03d}.png'))
            self.assertEqual(held, noise_crush.level_params(_PARAMS, self.histogram, ds))

    def test_level_one_is_untouched(self):
        before = _sha(self.level1)
        self._build(rule=True)
        self.assertEqual(_sha(self.level1), before)
        with Image.open(self.level1) as im:
            np.testing.assert_array_equal(np.asarray(im), self.codes)
        self.assertEqual(noise_crush.read_crush_params(self.level1), _PARAMS)


class TestTilesetLevel(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_tileset_tile_is_quantized_with_its_level(self):
        codes, histogram = _low_contrast_section(size=64)
        names = []
        for (i, (y, x)) in enumerate(((0, 0), (0, 32), (32, 0), (32, 32))):
            name = os.path.join(self.dir, f'q{i}.png')
            noise_crush.save_crushed_png(name, codes[y:y + 32, x:x + 32], _PARAMS)
            names.append(name)
        output = os.path.join(self.dir, 'out.png')
        level = noise_crush.level_params(_PARAMS, histogram, 2)
        tileset_functions.CreateOneTilesetTileWithPillow((32, 32), *names, OutputFileFullPath=output,
                                                         crush_params=level)
        self.assertEqual(noise_crush.read_crush_params(output), level)
        with Image.open(output) as im:
            shrunk = np.asarray(im)
        expected = noise_crush.resample_codes(codes, _PARAMS, level, (32, 32))
        np.testing.assert_array_equal(shrunk, expected)

    def test_without_level_params_codes_are_copied(self):
        codes = np.full((16, 16), 50, dtype=np.uint8)
        names = []
        for i in range(4):
            name = os.path.join(self.dir, f'c{i}.png')
            noise_crush.save_crushed_png(name, codes, _PARAMS)
            names.append(name)
        output = os.path.join(self.dir, 'copy.png')
        tileset_functions.CreateOneTilesetTileWithPillow((16, 16), *names, OutputFileFullPath=output)
        self.assertEqual(noise_crush.read_crush_params(output), _PARAMS)
        with Image.open(output) as im:
            np.testing.assert_array_equal(np.asarray(im), codes)


if __name__ == '__main__':
    unittest.main()
