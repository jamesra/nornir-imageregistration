"""Every float read of a crushed tile applies the tile's own chunks (James, 2026-12-12).

"All image loading should go through one function in nornir-imageregistration, and that function should recognize the
meta-data and apply it." ``LoadImage`` reads a tile's ``nornir_crush`` gain and, when flagged, its ``nornir_shade``
field, whatever the caller (registration, prune, diagnostics, assembly), in the caller's own value unit.
"""
from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator

import numpy as np
import pytest

import nornir_imageregistration
from nornir_imageregistration import noise_crush, tile_gains, tile_shading
from nornir_imageregistration.noise_crush import CrushParams

PARAMS = CrushParams(k=2.5, step=100, sigma=40.0, offset=-30, bits=8, source_dtype='uint16')
_RAW = (1.0, 0.004, 0.04, 0.006, -0.002, -0.01)
COEFFICIENTS_TEXT = tile_shading.format_coefficients(
    float(c) / float(tile_shading.evaluate(_RAW, 512, 512).mean()) for c in _RAW)
TILE = 64
GAIN = 1.15


def _attributes(flagged: bool) -> dict[str, str]:
    return {'TileShading': COEFFICIENTS_TEXT, 'TileShadingFlagged': str(flagged),
            'TileShadingChecksum': tile_shading.coefficients_checksum(COEFFICIENTS_TEXT, 64)}


@pytest.fixture
def folder() -> Iterator[str]:
    with tempfile.TemporaryDirectory() as root:
        yield root


def _write(folder: str, codes: np.ndarray, flagged: bool | None, gain: float | None = GAIN) -> str:
    path = os.path.join(folder, f'tile_{flagged}_{gain}.png')
    noise_crush.save_crushed_png(path, codes, PARAMS)
    shade_text = None if flagged is None else tile_shading.shade_chunk_text_from_attributes(_attributes(flagged))
    tile_gains.stamp_tile_chunks(path, gain if gain is not None else 1.0, shade_text)
    return path


def _codes() -> np.ndarray:
    rng = np.random.default_rng(5)
    return rng.integers(1, PARAMS.max_code, size=(TILE, TILE)).astype(PARAMS.storage_dtype)


def _expected_codes(codes: np.ndarray, gain: float, shading: tuple[float, ...] | None) -> np.ndarray:
    """The chunk format's formula: code' = (q + h) / (gain * f) - h."""
    h = 0.5 + PARAMS.offset / PARAMS.step
    f = tile_shading.evaluate(shading, *codes.shape) if shading is not None else 1.0
    return (codes.astype(np.float64) + h) / (gain * f) - h


def _load(path: str, **kwargs) -> np.ndarray:
    return np.asarray(nornir_imageregistration.LoadImage(path, dtype=np.float32, backend='numpy', **kwargs),
                      dtype=np.float64)


def test_a_registration_read_gets_gain_and_flagged_shading_in_its_own_unit(folder):
    """No value_scale (Translate, Grid, Prune): corrected codes divided by the dtype's maximum, as before."""
    codes = _codes()
    path = _write(folder, codes, flagged=True)
    expected = _expected_codes(codes, GAIN, tile_shading.parse_coefficients(COEFFICIENTS_TEXT))
    np.testing.assert_allclose(_load(path) * 255, expected, atol=2e-3)


def test_an_unflagged_field_is_applied_too(folder):
    """James, 2026-12-14: every section is corrected; the flag is a recorded judgement only."""
    codes = _codes()
    path = _write(folder, codes, flagged=False)
    expected = _expected_codes(codes, GAIN, tile_shading.parse_coefficients(COEFFICIENTS_TEXT))
    np.testing.assert_allclose(_load(path) * 255, expected, atol=2e-3)


def test_a_tile_without_gain_or_field_loads_unchanged(folder):
    codes = _codes()
    path = _write(folder, codes, flagged=None, gain=None)
    raw = nornir_imageregistration.LoadImage(path, dtype=np.float32, backend='numpy', apply_metadata=False)
    np.testing.assert_array_equal(_load(path), np.asarray(raw, dtype=np.float64))


def test_apply_metadata_false_returns_the_stored_codes(folder):
    codes = _codes()
    path = _write(folder, codes, flagged=True)
    np.testing.assert_allclose(_load(path, apply_metadata=False) * 255, codes, atol=1e-4)


def test_clipped_codes_stay_uniform_so_extrema_masks_still_find_them(folder):
    """Codes 0 and max_code become the corrected tile's minimum and maximum: a hole stays one extreme value."""
    codes = _codes()
    codes[:16, :16] = 0
    codes[-16:, -16:] = PARAMS.max_code
    path = _write(folder, codes, flagged=True)
    image = _load(path)
    assert np.ptp(image[:16, :16]) == 0
    assert np.ptp(image[-16:, -16:]) == 0
    assert image[0, 0] == image.min() and image[-1, -1] == image.max()
    mask = nornir_imageregistration.CreateExtremaMask(image, size_cutoff=0.01)
    # False marks extrema that registration leaves out.
    assert not mask[:16, :16].any() and not mask[-16:, -16:].any()


def test_assembly_scale_and_explicit_field_still_win(folder):
    """Assembly passes value_scale=max_code and the filter's field; the result is unchanged from before."""
    codes = _codes()
    path = _write(folder, codes, flagged=False)
    shading = tile_shading.parse_coefficients(COEFFICIENTS_TEXT)
    image = _load(path, value_scale=PARAMS.max_code, crush_shading=shading)
    np.testing.assert_allclose(image * PARAMS.max_code, _expected_codes(codes, GAIN, shading), atol=2e-3)
