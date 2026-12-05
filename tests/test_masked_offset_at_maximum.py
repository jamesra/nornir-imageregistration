"""Mosaic translate reads a pair's masked NCC at the significance maximum, not off it.

``masked_find_offset`` places the peak at the centre of mass of ``find_peak``'s thresholded
component. On the long, thin overlap strip of a translate pair the significance lobe is broad and
uneven, so that centre sits off the maximum, and the band-passed NCC, whose correlation length is a
few pixels, falls off fast: RC3-v2 1506 pair 107-108 read 0.225 at the centre of mass, 9 px from a
maximum of 0.553, and fell under the section's 0.222 cut. ``masked_find_offset_at_maximum`` uses
the batched path's peak (argmax, 3 x 3 centroid) on the same surfaces.

The strips here are 123 x 1024 like a ds4 RC3 vertical overlap, cut from fine texture over a strong
coarse one, B shifted by (7, -5).
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.ndimage

import nornir_imageregistration
from nornir_imageregistration import masked_correlation as mc

_SHIFT = (7, -5)


@pytest.fixture(autouse=True)
def _host_backend():
    nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)


def _strips(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    texture = (0.3 * scipy.ndimage.gaussian_filter(rng.standard_normal((400, 1100)), 1.5)
               + 8.0 * scipy.ndimage.gaussian_filter(rng.standard_normal((400, 1100)), 12))
    dy, dx = _SHIFT
    a = texture[100:223, 30:1054] + 0.3 * rng.standard_normal((123, 1024))
    b = texture[100 + dy:223 + dy, 30 + dx:1054 + dx] + 0.3 * rng.standard_normal((123, 1024))
    return a.astype(np.float32), b.astype(np.float32)


@pytest.mark.parametrize('seed', [6, 11, 21])
def test_the_peak_is_the_true_shift_and_the_ncc_is_read_there(seed: int) -> None:
    a, b = _strips(seed)
    valid = np.ones(a.shape, dtype=bool)
    result = mc.masked_find_offset_at_maximum(a, valid, b, valid, min_overlap_fraction=0.25)

    np.testing.assert_allclose(result.record.peak, _SHIFT, atol=0.5)

    f, f_valid = mc.masked_bandpass(a, valid, *mc.default_bandpass_sigmas(a.shape))
    g, g_valid = mc.masked_bandpass(b, valid, *mc.default_bandpass_sigmas(b.shape))
    ncc, overlap = mc.masked_ncc_surface(f, f_valid, g, g_valid, 0.25)
    significance = mc.significance_surface(ncc, overlap, np)
    best = np.unravel_index(int(np.nanargmax(significance)), significance.shape)
    assert result.ncc == pytest.approx(float(ncc[best]))
    assert result.overlap == int(overlap[best])
    assert result.record.weight > 0


def test_no_valid_shift_gives_weight_zero_and_nan() -> None:
    a, b = _strips(6)
    flat = np.full_like(b, 0.5)
    valid = np.ones(a.shape, dtype=bool)
    result = mc.masked_find_offset_at_maximum(a, valid, flat, valid, min_overlap_fraction=0.25)
    assert result.record.weight == 0
    assert np.isnan(result.ncc)
