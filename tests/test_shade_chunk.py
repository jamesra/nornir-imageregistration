"""The ``nornir_shade`` PNG chunk: a section's shade field carried in each crushed tile (James, q001411, 2026-12-10).

Plan ``.cursor/plans/tile_shading_correction.plan.md``, phase 3. The chunk is spliced into existing tiles without
re-encoding their pixels (``tile_gains.stamp_tile_chunks``), written with new tiles (``noise_crush.save_crushed_png``)
and copied into each pyramid level (``noise_crush.shrink_crushed_file``). A reader that follows the format in
``tile_shading.SHADE_PNG_TEXT_KEY`` reproduces what nornir's readers apply (``noise_crush.apply_unit_shading``).
"""
from __future__ import annotations

import json
import os
import struct
import tempfile
import zlib
from collections.abc import Iterator

import nornir_imageregistration
import numpy as np
import pytest
from nornir_imageregistration import noise_crush, tile_gains, tile_shading
from nornir_imageregistration.noise_crush import CrushParams
from PIL import Image

PARAMS = CrushParams(k=2.5, step=100, sigma=40.0, offset=-30, bits=8, source_dtype='uint16')
#: A vertical ramp with some curvature, normalized to mean 1 over the tile.
_RAW = (1.0, 0.004, 0.04, 0.006, -0.002, -0.01)
COEFFICIENTS_TEXT = tile_shading.format_coefficients(
    float(c) / float(tile_shading.evaluate(_RAW, 512, 512).mean()) for c in _RAW)
ATTRIBUTES = {'TileShading': COEFFICIENTS_TEXT, 'TileShadingFlagged': 'True',
              'TileShadingChecksum': tile_shading.coefficients_checksum(COEFFICIENTS_TEXT, 64)}
TILE = 96


@pytest.fixture
def folder() -> Iterator[str]:
    with tempfile.TemporaryDirectory() as root:
        yield root


def _codes(seed: int = 3, shape: tuple[int, int] = (TILE, TILE)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(1, PARAMS.max_code, size=shape).astype(PARAMS.storage_dtype)


def _chunks(path: str) -> list[tuple[bytes, bytes]]:
    """Every chunk of a PNG as (type, data), in file order."""
    with open(path, 'rb') as f:
        data = f.read()
    out = []
    pos = 8
    while pos < len(data):
        length, chunk_type = struct.unpack('>I4s', data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        assert struct.unpack('>I', data[pos + 8 + length:pos + 12 + length])[0] == zlib.crc32(chunk_type + body)
        out.append((chunk_type, body))
        pos += 12 + length
    return out


def _texts(path: str) -> dict[str, str]:
    with Image.open(path) as im:
        return dict(getattr(im, 'text', {}))


def _image_data(path: str) -> bytes:
    """The IDAT bytes and every chunk after them: what a splice must not change."""
    chunks = _chunks(path)
    first = next(i for i, (t, _) in enumerate(chunks) if t == b'IDAT')
    return b''.join(t + d for t, d in chunks[first:])


def _pixels(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im).copy()


def _shade_text() -> str:
    text = tile_shading.shade_chunk_text_from_attributes(ATTRIBUTES)
    assert text is not None
    return text


def test_the_chunk_round_trips_and_matches_the_filter_record():
    text = _shade_text()
    chunk = tile_shading.ShadeChunk.from_text(text)
    assert chunk.coefficients == tile_shading.parse_coefficients(COEFFICIENTS_TEXT)
    assert chunk.flagged is True
    assert chunk.checksum == ATTRIBUTES['TileShadingChecksum']
    assert chunk.to_text() == text
    values = json.loads(text)
    assert values['version'] == tile_shading.SHADE_CHUNK_VERSION
    assert values['terms'] == ['1', 'x', 'y', 'x^2', 'xy', 'y^2']
    assert 'width' in values['coordinates'] and 'row 0' in values['coordinates']
    unflagged = tile_shading.shade_chunk_text_from_attributes(dict(ATTRIBUTES, TileShadingFlagged='False'))
    assert unflagged is not None and tile_shading.ShadeChunk.from_text(unflagged).flagged is False
    assert tile_shading.shade_chunk_text_from_attributes({'TileShading': COEFFICIENTS_TEXT}) is None
    assert tile_shading.shade_chunk_checksum(None) is None
    with pytest.raises(ValueError):
        tile_shading.ShadeChunk.from_text(json.dumps(dict(values, version=99)))


def test_a_splice_keeps_the_pixels_byte_for_byte_and_the_file_time(folder):
    path = os.path.join(folder, '000.png')
    noise_crush.save_crushed_png(path, _codes(), PARAMS)
    tile_gains.stamp_gain_png(path, 1.25)
    data_before, pixels_before, texts_before = _image_data(path), _pixels(path), _texts(path)
    os.utime(path, ns=(1_600_000_000_000_000_000, 1_600_000_000_123_456_789))
    mtime = os.stat(path).st_mtime_ns

    assert tile_gains.stamp_tile_chunks(path, None, _shade_text())
    assert _image_data(path) == data_before  # IDAT and IEND untouched
    np.testing.assert_array_equal(_pixels(path), pixels_before)
    assert os.stat(path).st_mtime_ns == mtime
    texts = _texts(path)
    assert texts[noise_crush.PNG_TEXT_KEY] == texts_before[noise_crush.PNG_TEXT_KEY]
    assert texts[tile_shading.SHADE_PNG_TEXT_KEY] == _shade_text()
    # Both text chunks precede the image data, so a header-only read finds them.
    types = [t for t, _ in _chunks(path)]
    assert types.index(b'IDAT') > max(i for i, t in enumerate(types) if t == b'tEXt')
    assert not [n for n in os.listdir(folder) if n != '000.png']  # no temporary file left


def test_a_second_splice_writes_nothing(folder):
    path = os.path.join(folder, '000.png')
    noise_crush.save_crushed_png(path, _codes(), PARAMS)
    assert tile_gains.stamp_tile_chunks(path, None, _shade_text())
    with open(path, 'rb') as f:
        stamped = f.read()
    os.utime(path, ns=(1_600_000_000_000_000_000, 1_600_000_000_000_000_000))
    assert not tile_gains.stamp_tile_chunks(path, None, _shade_text())
    with open(path, 'rb') as f:
        assert f.read() == stamped
    assert os.stat(path).st_mtime_ns == 1_600_000_000_000_000_000


def test_a_changed_field_replaces_the_chunk_and_none_removes_it(folder):
    path = os.path.join(folder, '000.png')
    noise_crush.save_crushed_png(path, _codes(), PARAMS, shade_text=_shade_text())
    data = _image_data(path)
    other = tile_shading.shade_chunk_text_from_attributes(dict(ATTRIBUTES, TileShadingFlagged='False'))
    assert tile_gains.stamp_tile_chunks(path, None, other)
    assert _texts(path)[tile_shading.SHADE_PNG_TEXT_KEY] == other
    assert sum(1 for t, d in _chunks(path) if t == b'tEXt' and d.startswith(b'nornir_shade\0')) == 1
    assert tile_gains.stamp_tile_chunks(path, None, None)
    assert tile_shading.SHADE_PNG_TEXT_KEY not in _texts(path)
    assert _image_data(path) == data
    assert not tile_gains.stamp_tile_chunks(path, None, None)


def test_gain_and_chunk_in_one_rewrite(folder):
    """TileGains writes a new gain and the chunk together; the gain is what stamp_gain_png writes."""
    path = os.path.join(folder, '000.png')
    reference = os.path.join(folder, 'reference.png')
    noise_crush.save_crushed_png(path, _codes(), PARAMS)
    noise_crush.save_crushed_png(reference, _codes(), PARAMS)
    tile_gains.stamp_gain_png(reference, 0.875)
    data = _image_data(path)
    assert tile_gains.stamp_tile_chunks(path, 0.875, _shade_text())
    assert _texts(path)[noise_crush.PNG_TEXT_KEY] == _texts(reference)[noise_crush.PNG_TEXT_KEY]
    assert tile_gains.read_gain_png(path) == 0.875
    assert _image_data(path) == data
    assert not tile_gains.stamp_tile_chunks(path, 0.875, _shade_text())


def test_new_tiles_and_pyramid_levels_carry_the_chunk(folder):
    level1 = os.path.join(folder, '001.png')
    level2 = os.path.join(folder, '002.png')
    noise_crush.save_crushed_png(level1, _codes(), PARAMS, shade_text=_shade_text())
    target = noise_crush.level_params(PARAMS, np.bincount(_codes().ravel(), minlength=PARAMS.max_code + 1), 2)
    noise_crush.shrink_crushed_file(level1, level2, 0.5, PARAMS, target)
    assert _texts(level2)[tile_shading.SHADE_PNG_TEXT_KEY] == _shade_text()
    # Without a chunk in the source the level has none.
    plain = os.path.join(folder, 'plain.png')
    plain2 = os.path.join(folder, 'plain2.png')
    noise_crush.save_crushed_png(plain, _codes(), PARAMS)
    noise_crush.shrink_crushed_file(plain, plain2, 0.5, PARAMS, target)
    assert tile_shading.SHADE_PNG_TEXT_KEY not in _texts(plain2)


def test_the_chunk_does_not_change_the_encoded_pixels(folder):
    with_chunk = os.path.join(folder, 'a.png')
    without = os.path.join(folder, 'b.png')
    noise_crush.save_crushed_png(with_chunk, _codes(), PARAMS, shade_text=_shade_text())
    noise_crush.save_crushed_png(without, _codes(), PARAMS)
    assert _image_data(with_chunk) == _image_data(without)


def _reference_reader(path: str) -> np.ndarray:
    """A reader outside nornir, written from the format in ``tile_shading.SHADE_PNG_TEXT_KEY`` alone: the tile's
    gain- and shade-corrected codes (float, not rounded)."""
    with Image.open(path) as im:
        texts = dict(getattr(im, 'text', {}))
        q = np.asarray(im)
    crush = json.loads(texts['nornir_crush'])
    shade = json.loads(texts['nornir_shade'])
    assert shade['version'] == 1 and shade['flagged']
    h = 0.5 + crush['offset'] / crush['step']
    gain = crush.get('gain', 1.0)
    height, width = q.shape
    x = ((np.arange(width) + 0.5) / width * 2 - 1)[None, :]
    y = ((np.arange(height) + 0.5) / height * 2 - 1)[:, None]
    c0, c1, c2, c3, c4, c5 = shade['coefficients']
    f = c0 + c1 * x + c2 * y + c3 * x * x + c4 * x * y + c5 * y * y
    inv = (1.0 / f).astype(np.float32)  # once per section and tile size
    table = (np.arange(2 ** crush['bits']) + h) / gain  # once per tile
    return table[q] * inv - h  # one multiply-add per pixel


@pytest.mark.parametrize('shape', [(TILE, TILE), (48, 40)])  # a level-1 tile and a coarser level's own grid
def test_a_reader_following_the_chunk_reproduces_nornir(folder, shape):
    path = os.path.join(folder, '000.png')
    noise_crush.save_crushed_png(path, _codes(7, shape), PARAMS)
    tile_gains.stamp_tile_chunks(path, 1.15, _shade_text())

    reference = _reference_reader(path)
    nornir = nornir_imageregistration.LoadImage(
        path, dtype=np.float32, backend='numpy', value_scale=PARAMS.max_code, crush_gain=True,
        crush_shading=tile_shading.applied_coefficients(ATTRIBUTES))
    nornir_codes = np.asarray(nornir, dtype=np.float64) * PARAMS.max_code
    assert np.abs(nornir_codes - reference).max() < 1e-3  # float32 rounding, far below a code
    # The codes nornir writes are the reader's rounded codes, except at an exact half-code tie.
    written = noise_crush.codes_from_unit_image(nornir, PARAMS)
    expected = np.clip(np.rint(reference), 0, PARAMS.max_code)
    tie = np.abs(np.abs(reference - np.floor(reference)) - 0.5) < 1e-3
    assert np.array_equal(written[~tie], expected[~tie])
