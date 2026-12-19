"""A pyramid tile is built without a stat per source tile, and in-memory sources are decoded without the thread pool."""
import io
import os

import numpy as np
import pytest
from PIL import Image

from nornir_imageregistration import tileset_functions

TILE = 32


def _png(value: int) -> bytes:
    """An encoded TILE x TILE grey tile."""
    out = io.BytesIO()
    Image.fromarray(np.full((TILE, TILE), value, dtype=np.uint8)).save(out, format="PNG")
    return out.getvalue()


class _CountingExecutor:
    """An executor that counts submissions and runs them in the calling thread."""

    def __init__(self) -> None:
        self.submitted = 0

    def submit(self, fn, *args, **kwargs):
        from concurrent.futures import Future
        self.submitted += 1
        future: Future = Future()
        future.set_result(fn(*args, **kwargs))
        return future


def test_files_that_load_are_not_statted(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Four readable source files: no os.path.isfile on any of them (a create per source on a network share)."""
    paths = []
    for i in range(4):
        p = tmp_path / f"s{i}.png"
        p.write_bytes(_png(50 + i))
        paths.append(str(p))
    probed: list[str] = []
    real_isfile = os.path.isfile
    monkeypatch.setattr(tileset_functions.os.path, "isfile", lambda p: probed.append(str(p)) or real_isfile(p))
    out = tmp_path / "out.png"
    tileset_functions.CreateOneTilesetTileWithPillow((TILE, TILE), *paths, str(out), executor=_CountingExecutor())
    assert out.exists()
    assert not [p for p in probed if p in paths]


def test_in_memory_sources_skip_the_executor(tmp_path) -> None:
    """Tiles held in memory are decoded inline: no thread-pool submission, same output as from files."""
    blobs = [_png(50 + i) for i in range(4)]
    executor = _CountingExecutor()
    built: list[bytes] = []
    tileset_functions.CreateOneTilesetTileWithPillow((TILE, TILE), *blobs, str(tmp_path / "x.png"),
                                                     executor=executor, output_sink=built.append)
    assert executor.submitted == 0
    assert Image.open(io.BytesIO(built[0])).size == (TILE, TILE)


def test_present_but_unreadable_source_still_fails_the_level(tmp_path) -> None:
    """A source file that exists and does not decode is reported, as before: it is not treated as empty space."""
    good = tmp_path / "good.png"
    good.write_bytes(_png(80))
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")
    missing = str(tmp_path / "missing.png")
    with pytest.raises(OSError, match="1 of 3 source tile"):
        tileset_functions.CreateOneTilesetTileWithPillow(
            (TILE, TILE), str(good), str(good), str(bad), missing, str(tmp_path / "out.png"),
            executor=_CountingExecutor())
