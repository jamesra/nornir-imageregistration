"""Returning this process's cached CuPy memory to the driver.

Tile assembly, GPU image conversion and StosBrute GPU workers return their CuPy device and pinned pool blocks so
that other processes sharing the GPU can use them. These tests pin what a release does, using a fake CuPy module:
the device pool is freed first, then the pinned pool when CuPy has one; on the NumPy thunk nothing happens and
nothing is raised; an error from the pool is not swallowed.
"""
from __future__ import annotations

import types
import unittest
from collections.abc import Callable
from unittest import mock

import nornir_imageregistration
from nornir_imageregistration import cupy_thunk, mosaic_tileset
from nornir_imageregistration.core import _core

_RELEASES: dict[str, Callable[[], None]] = {
    'mosaic_tileset._release_gpu_cache': mosaic_tileset._release_gpu_cache,
    '_core._free_cupy_convert_pools': _core._free_cupy_convert_pools,
}


class _FakePool:
    """A CuPy memory pool that records each ``free_all_blocks`` call by name."""

    _name: str
    _calls: list[str]
    _error: BaseException | None

    def __init__(self, name: str, calls: list[str], error: BaseException | None = None) -> None:
        self._name = name
        self._calls = calls
        self._error = error

    def free_all_blocks(self) -> None:
        """Record the call, then raise the configured error if there is one."""
        self._calls.append(self._name)
        if self._error is not None:
            raise self._error


class TestReleaseCupyMemoryPools(unittest.TestCase):

    def _use_cp(self, cp: types.ModuleType | types.SimpleNamespace, has_cupy: bool) -> None:
        """Make *cp* the CuPy module every release reads, with ``HasCupy()`` agreeing with it."""
        for patch in (mock.patch.object(nornir_imageregistration, 'cp', cp),
                      mock.patch.object(_core, 'cp', cp),
                      mock.patch.object(nornir_imageregistration, 'HasCupy', return_value=has_cupy)):
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def _fake_cp(calls: list[str], pinned: bool = True,
                 device_error: BaseException | None = None) -> types.SimpleNamespace:
        """A CuPy stand-in with a device pool and, when *pinned*, a pinned pool; other attributes are absent."""
        device_pool = _FakePool('device', calls, device_error)
        cp = types.SimpleNamespace(get_default_memory_pool=lambda: device_pool)
        if pinned:
            pinned_pool = _FakePool('pinned', calls)
            cp.get_default_pinned_memory_pool = lambda: pinned_pool
        return cp

    def test_device_blocks_are_freed_before_pinned_blocks(self) -> None:
        for name, release in _RELEASES.items():
            with self.subTest(release=name):
                calls: list[str] = []
                self._use_cp(self._fake_cp(calls), has_cupy=True)
                release()
                self.assertEqual(calls, ['device', 'pinned'])

    def test_a_cupy_without_a_pinned_pool_frees_device_blocks_only(self) -> None:
        for name, release in _RELEASES.items():
            with self.subTest(release=name):
                calls: list[str] = []
                self._use_cp(self._fake_cp(calls, pinned=False), has_cupy=True)
                release()
                self.assertEqual(calls, ['device'])

    def test_each_release_frees_again(self) -> None:
        for name, release in _RELEASES.items():
            with self.subTest(release=name):
                calls: list[str] = []
                self._use_cp(self._fake_cp(calls), has_cupy=True)
                release()
                release()
                self.assertEqual(calls, ['device', 'pinned', 'device', 'pinned'])

    def test_the_numpy_thunk_is_left_alone(self) -> None:
        self.assertFalse(hasattr(cupy_thunk, 'get_default_memory_pool'),
                         "the thunk has no memory pool; the no-op case below would test nothing")
        for name, release in _RELEASES.items():
            with self.subTest(release=name):
                self._use_cp(cupy_thunk, has_cupy=False)
                release()  # no AttributeError

    def test_a_pool_error_is_raised_and_the_pinned_pool_is_not_freed(self) -> None:
        for name, release in _RELEASES.items():
            with self.subTest(release=name):
                calls: list[str] = []
                self._use_cp(self._fake_cp(calls, device_error=RuntimeError('cudaErrorIllegalAddress')),
                             has_cupy=True)
                with self.assertRaises(RuntimeError):
                    release()
                self.assertEqual(calls, ['device'])


if __name__ == '__main__':
    unittest.main()
