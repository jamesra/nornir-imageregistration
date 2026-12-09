"""Transient share errors (EAGAIN/EBUSY) on tile writes are retried; a failed write leaves no file.

RC1 BuildTilePyramids on a CIFS mount of storage2 failed 54 tiles of one level with EAGAIN while saving them
(2026-12-07); the same section built cleanly when rerun.
"""
import errno
import os

import nornir_imageregistration
import numpy as np
import pytest
from nornir_imageregistration import io_retry, noise_crush
from PIL import Image


def _no_sleep(seconds: float) -> None:
    pass


def _read(path: str) -> bytes:
    with open(path, 'rb') as f:
        return f.read()


def _write_bytes(data: bytes):
    def write(path: str) -> None:
        with open(path, 'wb') as f:
            f.write(data)

    return write


def _failing(failures: int, error_number: int, write):
    """*write*, raising OSError(*error_number*) after writing half the bytes, for the first *failures* calls."""
    calls = {'n': 0}

    def flaky(path: str) -> None:
        calls['n'] += 1
        if calls['n'] <= failures:
            with open(path, 'wb') as f:
                f.write(b'partial')
            raise OSError(error_number, os.strerror(error_number))
        write(path)

    return flaky, calls


class TestWriteWithIoRetry:
    def test_retries_eagain_then_succeeds(self, tmp_path):
        target = str(tmp_path / 'tile.png')
        write, calls = _failing(2, errno.EAGAIN, _write_bytes(b'whole tile'))
        delays = []
        io_retry.write_with_io_retry(target, write, sleep=delays.append)
        assert calls['n'] == 3
        assert delays == [io_retry.WRITE_BASE_DELAY, io_retry.WRITE_BASE_DELAY * 2]
        assert _read(target) == b'whole tile'
        assert os.listdir(tmp_path) == ['tile.png']

    def test_retries_ebusy(self, tmp_path):
        target = str(tmp_path / 'tile.png')
        write, calls = _failing(1, errno.EBUSY, _write_bytes(b'x'))
        io_retry.write_with_io_retry(target, write, sleep=_no_sleep)
        assert calls['n'] == 2

    def test_success_does_not_sleep(self, tmp_path):
        target = str(tmp_path / 'tile.png')
        delays = []
        io_retry.write_with_io_retry(target, _write_bytes(b'x'), sleep=delays.append)
        assert delays == []

    def test_always_eagain_fails_and_leaves_nothing(self, tmp_path):
        target = str(tmp_path / 'tile.png')
        write, calls = _failing(100, errno.EAGAIN, _write_bytes(b'x'))
        with pytest.raises(OSError) as info:
            io_retry.write_with_io_retry(target, write, sleep=_no_sleep)
        assert info.value.errno == errno.EAGAIN
        assert calls['n'] == io_retry.WRITE_ATTEMPTS
        assert os.listdir(tmp_path) == []

    def test_eacces_is_not_retried(self, tmp_path):
        target = str(tmp_path / 'tile.png')
        write, calls = _failing(1, errno.EACCES, _write_bytes(b'x'))
        with pytest.raises(OSError) as info:
            io_retry.write_with_io_retry(target, write, sleep=_no_sleep)
        assert info.value.errno == errno.EACCES
        assert calls['n'] == 1
        assert os.listdir(tmp_path) == []

    def test_replaces_an_existing_tile(self, tmp_path):
        target = str(tmp_path / 'tile.png')
        _write_bytes(b'old')(target)
        io_retry.write_with_io_retry(target, _write_bytes(b'new'), sleep=_no_sleep)
        assert _read(target) == b'new'


def _eagain_on_saves(monkeypatch, target: str, failures: int) -> dict:
    """Make the first *failures* ``Image.save`` calls to *target* raise EAGAIN."""
    real_save = Image.Image.save
    calls = {'failed': 0}

    def save(self, fp, *args, **kwargs):
        if isinstance(fp, str) and fp == target and calls['failed'] < failures:
            calls['failed'] += 1
            raise OSError(errno.EAGAIN, 'Resource temporarily unavailable')
        return real_save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, 'save', save)
    return calls


def test_shrink_writes_the_same_bytes_as_a_direct_save(tmp_path):
    """The retry wrapper keeps the PNG byte for byte."""
    source = str(tmp_path / 'source.png')
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (64, 64), dtype=np.uint8)).save(source)
    target = str(tmp_path / 'shrunk.png')
    nornir_imageregistration.Shrink(source, target, 0.5)

    expected = str(tmp_path / 'expected.png')
    with Image.open(source) as img:
        img.resize(size=(32, 32), resample=Image.Resampling.LANCZOS).save(expected)
    assert _read(target) == _read(expected)


def test_shrink_retries_eagain_on_the_write(tmp_path, monkeypatch):
    source = str(tmp_path / 'source.png')
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(source)
    target = str(tmp_path / 'shrunk.png')
    calls = _eagain_on_saves(monkeypatch, target, failures=1)
    nornir_imageregistration.Shrink(source, target, 0.5)
    assert calls['failed'] == 1
    with Image.open(target) as img:
        assert img.size == (8, 8)
    assert sorted(os.listdir(tmp_path)) == ['shrunk.png', 'source.png']


def _eagain_on_opens(monkeypatch, source: str, failures: int) -> dict:
    """Make the first *failures* ``Image.open`` calls of *source* raise EAGAIN (RC1_Crush 228, 2026-12-09)."""
    real_open = Image.open
    calls = {'failed': 0}

    def open_(fp, *args, **kwargs):
        if isinstance(fp, str) and fp == source and calls['failed'] < failures:
            calls['failed'] += 1
            raise OSError(errno.EAGAIN, 'Resource temporarily unavailable')
        return real_open(fp, *args, **kwargs)

    monkeypatch.setattr(Image, 'open', open_)
    return calls


def test_shrink_retries_eagain_on_the_source_read(tmp_path, monkeypatch):
    source = str(tmp_path / 'source.png')
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(source)
    target = str(tmp_path / 'shrunk.png')
    calls = _eagain_on_opens(monkeypatch, source, failures=1)
    nornir_imageregistration.Shrink(source, target, 0.5)
    assert calls['failed'] == 1
    with Image.open(target) as img:
        assert img.size == (8, 8)


def test_shrink_crushed_file_retries_eagain_on_the_source_read(tmp_path, monkeypatch):
    params = noise_crush.CrushParams(k=1.0, step=4, sigma=2.0, offset=0, bits=8, source_dtype='uint16')
    source = str(tmp_path / 'source.png')
    noise_crush.save_crushed_png(source, np.full((16, 16), 7, dtype=np.uint8), params)
    target = str(tmp_path / 'shrunk.png')
    calls = _eagain_on_opens(monkeypatch, source, failures=2)
    noise_crush.shrink_crushed_file(source, target, 0.5, params, params)
    assert calls['failed'] == 2
    assert noise_crush.read_crush_params(target) is not None


def test_shrink_crushed_file_retries_eagain_on_the_write(tmp_path, monkeypatch):
    params = noise_crush.CrushParams(k=1.0, step=4, sigma=2.0, offset=0, bits=8, source_dtype='uint16')
    source = str(tmp_path / 'source.png')
    noise_crush.save_crushed_png(source, np.full((16, 16), 7, dtype=np.uint8), params)
    target = str(tmp_path / 'shrunk.png')
    calls = _eagain_on_saves(monkeypatch, target, failures=1)
    noise_crush.shrink_crushed_file(source, target, 0.5, params, params)
    assert calls['failed'] == 1
    assert noise_crush.read_crush_params(target) is not None
    assert sorted(os.listdir(tmp_path)) == ['shrunk.png', 'source.png']
