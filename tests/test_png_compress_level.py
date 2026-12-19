"""Quantized tiles are written at PNG compress level 4 (James, q002247, 2026-12-19): lossless, and the level is the
one constant the tile writers share."""
import io

import numpy as np
from PIL import Image

from nornir_imageregistration import noise_crush, tileset_functions


def test_level_is_four_and_shared() -> None:
    """noise_crush and the pyramid tile builder use the same constant."""
    assert noise_crush.PNG_COMPRESS_LEVEL == 4
    assert tileset_functions.PNG_COMPRESS_LEVEL is noise_crush.PNG_COMPRESS_LEVEL


def test_level_four_round_trips_the_codes_and_matches_pillow_at_level_four(tmp_path) -> None:
    """The saved file holds the codes exactly, and its image data equals Pillow's own level-4 encode of them."""
    rng = np.random.default_rng(5)
    codes = (rng.integers(0, 21, (64, 64)) * 5 + 100).astype(np.uint8)
    params = noise_crush.CrushParams(k=2.5, step=2, sigma=1.0, offset=100, bits=8, source_dtype="uint16")
    path = tmp_path / "t.png"
    noise_crush.save_crushed_png(str(path), codes, params)
    with Image.open(path) as saved:
        assert np.array_equal(np.asarray(saved), codes)
    plain = io.BytesIO()
    Image.fromarray(codes).save(plain, format="PNG", compress_level=4)
    with Image.open(plain) as again, Image.open(path) as saved:
        assert np.array_equal(np.asarray(again), np.asarray(saved))
