"""Cross-power whitening has no absolute floor: the result is the same at any intensity scale (q002324)."""

from __future__ import annotations

import unittest

import numpy as np

from nornir_imageregistration import batched_phase_correlation
from nornir_imageregistration.phasecorrelation import (
    DEFAULT_CORRELATION_COEFFICIENT,
    fft_phase_correlation,
    whiten_cross_power,
)


def _pair(scale: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1230)
    image = rng.random((64, 64))
    shifted = np.roll(image, (5, -3), axis=(0, 1))
    return image * scale, shifted * scale


class TestWhitenCrossPower(unittest.TestCase):
    def test_closed_form(self) -> None:
        """Each nonzero entry becomes x / |x|^cc; an exact zero stays zero."""
        x = np.array([3 + 4j, 0j, -1e-12 + 0j], dtype=np.complex128)
        out = whiten_cross_power(x.copy(), DEFAULT_CORRELATION_COEFFICIENT)
        expected = np.array([(3 + 4j) / 5 ** DEFAULT_CORRELATION_COEFFICIENT, 0j,
                             -1e-12 / 1e-12 ** DEFAULT_CORRELATION_COEFFICIENT])
        np.testing.assert_allclose(out, expected, rtol=1e-12)

    def test_nan_stays_nan_without_warning(self) -> None:
        x = np.array([np.nan + 0j, 1 + 0j])
        with np.errstate(all='raise'):
            out = whiten_cross_power(x, 0.65)
        self.assertTrue(np.isnan(out[0]))

    def test_peak_independent_of_intensity_scale(self) -> None:
        """0-1, 0-255 and 0-65535 inputs give the same correlation image, up to the scale factor."""
        corr = {}
        for scale in (1.0, 255.0, 65535.0):
            a, b = _pair(scale)
            fa, fb = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
            corr[scale] = fft_phase_correlation(fa, fb)
        peaks = {s: np.unravel_index(np.argmax(c), c.shape) for s, c in corr.items()}
        self.assertEqual(len(set(peaks.values())), 1)
        for s in (255.0, 65535.0):
            np.testing.assert_allclose(corr[s] / np.abs(corr[s]).max(), corr[1.0] / np.abs(corr[1.0]).max(),
                                       atol=1e-9)

    def test_batched_matches_serial(self) -> None:
        a, b = _pair(255.0)
        fa, fb = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
        serial = fft_phase_correlation(fa, fb)
        batched = batched_phase_correlation.batched_image_phase_correlation(a[None], b[None])[0]
        np.testing.assert_allclose(batched, serial, rtol=1e-6, atol=1e-6 * np.abs(serial).max())


if __name__ == '__main__':
    unittest.main()
