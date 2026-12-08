"""GenerateNoise casts noise near 0 to float16/float32 without numpy's underflow warning, values unchanged.

TEMAlign logged "RuntimeWarning: underflow encountered in cast" from image_stats.GenerateNoise (Docs RC, 1.7.41):
noise around an image whose min is 0 holds values below float16's smallest normal.
"""
from __future__ import annotations

import unittest
import warnings

import numpy as np
from nornir_imageregistration.image_stats import ImageStats, SnapBelowNormalForCast


def _values_around_zero(dtype: np.dtype) -> np.ndarray:
    """float64 values spanning the target's subnormal range, its normal edge, ties and ordinary values."""
    info = np.finfo(dtype)
    step = float(info.smallest_subnormal)
    rng = np.random.default_rng(1234)
    spread = rng.uniform(-2.0, 2.0, 20000) * float(info.smallest_normal)
    ties = (np.arange(-50, 50) + 0.5) * step  # exactly halfway between subnormals: half-to-even must match
    edge = np.array([0.0, -0.0, step, -step, step / 2, step * 0.49, step * 0.51,
                     float(info.smallest_normal), -float(info.smallest_normal),
                     float(info.smallest_normal) * (1 - 2 ** -30), 0.25, -0.75, 1.0])
    return np.concatenate([spread, ties, edge, rng.standard_normal(1000)])


class TestSnapBelowNormalForCast(unittest.TestCase):
    def test_same_bits_as_plain_cast_and_no_underflow(self) -> None:
        for dtype in (np.dtype(np.float16), np.dtype(np.float32)):
            with self.subTest(dtype=dtype.name):
                values = _values_around_zero(dtype)
                with np.errstate(under='ignore'):
                    expected = values.astype(dtype)
                with np.errstate(under='raise'):
                    got = SnapBelowNormalForCast(values.copy(), dtype, np).astype(dtype)
                np.testing.assert_array_equal(got.view(np.uint16 if dtype.itemsize == 2 else np.uint32),
                                              expected.view(np.uint16 if dtype.itemsize == 2 else np.uint32))

    def test_plain_cast_does_underflow(self) -> None:
        """Guards the test above: without the snap these values do raise the flag."""
        values = _values_around_zero(np.dtype(np.float16))
        with np.errstate(under='raise'), self.assertRaises(FloatingPointError):
            values.astype(np.float16)

    def test_same_width_and_integer_targets_are_untouched(self) -> None:
        values = np.array([1e-320, 0.5])
        self.assertIs(SnapBelowNormalForCast(values, np.dtype(np.float64), np), values)
        self.assertEqual(SnapBelowNormalForCast(values, np.dtype(np.uint8), np)[0], 1e-320)


class TestGenerateNoiseNoUnderflowWarning(unittest.TestCase):
    def test_float16_noise_around_zero_does_not_warn(self) -> None:
        image = np.zeros((64, 64), dtype=np.float32)
        # min 0, median 0, small std: much of the noise is below float16's smallest normal. 2**-10 is exact in float16,
        # so clipping to max does not round above it.
        image[::2, ::2] = 2.0 ** -10
        stats = ImageStats.CalcStats(image)
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            out = stats.GenerateNoise((256, 256), dtype=np.float16, xp=np)
        self.assertEqual(out.dtype, np.float16)
        self.assertGreaterEqual(float(out.min()), stats.min)
        self.assertLessEqual(float(out.max()), stats.max)


if __name__ == '__main__':
    unittest.main()
