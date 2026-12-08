"""TilesToImageParallel names the ``__main__`` guard when the pool cannot start (Docs RC round 41).

A script without ``if __name__ == "__main__":`` makes every spawned worker re-run it; the worker's own
pool start then raises multiprocessing's "bootstrapping phase" RuntimeError. The pool is replaced here by
a stub that raises that error, so the test needs no subprocess.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import nornir_imageregistration
from nornir_imageregistration import assemble_tiles
from nornir_imageregistration.transforms.rigid import Rigid

_BOOTSTRAP_TEXT = ('An attempt has been made to start a new process before the\n'
                   '        current process has finished its bootstrapping phase.')


class _RaisingPool:
    """Pool stub whose add_task raises the given exception."""

    _exc: BaseException

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def add_task(self, *args, **kwargs):
        """Raise the configured exception, as a pool that cannot start would."""
        raise self._exc


def _two_tile_tileset(tmp_dir: str) -> nornir_imageregistration.mosaic_tileset.MosaicTileset:
    """Two overlapping 32x32 tiles in a row."""
    paths = []
    transforms = []
    rng = np.random.default_rng(seed=41)
    for i in range(2):
        path = os.path.join(tmp_dir, f'{i}.png')
        nornir_imageregistration.SaveImage(path, rng.random((32, 32)).astype(np.float32), bpp=8)
        paths.append(path)
        transforms.append(Rigid(target_offset=(0.0, i * 24.0)))
    return nornir_imageregistration.mosaic_tileset.Create(transforms, paths, image_to_source_space_scale=1.0)


class TestMissingMainGuardMessage(unittest.TestCase):

    def test_bootstrap_error_names_main_guard(self):
        original = RuntimeError(_BOOTSTRAP_TEXT)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tileset = _two_tile_tileset(tmp_dir)
            with self.assertRaises(RuntimeError) as ctx:
                assemble_tiles.TilesToImageParallel(tileset, pool=_RaisingPool(original))
        self.assertIn('if __name__ == "__main__":', str(ctx.exception))
        self.assertIs(ctx.exception.__cause__, original)

    def test_other_runtime_error_passes_unchanged(self):
        original = RuntimeError('some other pool failure')
        with tempfile.TemporaryDirectory() as tmp_dir:
            tileset = _two_tile_tileset(tmp_dir)
            with self.assertRaises(RuntimeError) as ctx:
                assemble_tiles.TilesToImageParallel(tileset, pool=_RaisingPool(original))
        self.assertIs(ctx.exception, original)


_UNGUARDED_SCRIPT = '''\
import multiprocessing
import os
import sys

import numpy as np

import nornir_imageregistration
from nornir_imageregistration import assemble_tiles
from nornir_imageregistration.transforms.rigid import Rigid

multiprocessing.set_start_method('spawn', force=True)
paths, transforms = [], []
rng = np.random.default_rng(seed=41)
for i in range(2):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'{i}.png')
    nornir_imageregistration.SaveImage(path, rng.random((32, 32)).astype(np.float32), bpp=8)
    paths.append(path)
    transforms.append(Rigid(target_offset=(0.0, i * 24.0)))
tileset = nornir_imageregistration.mosaic_tileset.Create(transforms, paths, image_to_source_space_scale=1.0)
assemble_tiles.TilesToImageParallel(tileset)
print('ASSEMBLED', flush=True)
'''

_TIMEOUT_S = 120


class TestUnguardedScriptFailsPromptly(unittest.TestCase):
    """Docs RC round 43: the unguarded script hung until Ctrl+C (multiprocessing.Pool respawned the dying workers)."""

    def test_unguarded_script_exits_with_the_guard_message(self):
        with tempfile.TemporaryDirectory() as work:
            script = os.path.join(work, 'script.py')
            log = os.path.join(work, 'out.txt')
            with open(script, 'w', encoding='utf-8') as f:
                f.write(_UNGUARDED_SCRIPT)
            kwargs: dict = ({'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == 'win32'
                            else {'start_new_session': True})
            with open(log, 'w', encoding='utf-8') as out:
                proc = subprocess.Popen([sys.executable, script], stdout=out, stderr=subprocess.STDOUT, cwd=work,
                                        **kwargs)
                try:
                    code = proc.wait(timeout=_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    if sys.platform == 'win32':
                        subprocess.run(['taskkill', '/T', '/F', '/PID', str(proc.pid)], capture_output=True,
                                       check=False)
                    else:
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    code = None
            with open(log, encoding='utf-8', errors='replace') as f:
                text = f.read()
        self.assertIsNotNone(code, f'script still running after {_TIMEOUT_S} s:\n{text[-2000:]}')
        self.assertNotEqual(0, code, text)
        self.assertIn('MissingMainGuardError', text)
        self.assertIn('if __name__ == "__main__":', text)


if __name__ == '__main__':
    unittest.main()
