"""Default backend selection checks for a CUDA device before keeping CuPy.

CuPy importing is not enough: in a container without a GPU driver every CuPy call
raised ``cudaErrorInsufficientDriver`` (62 A-class failures, Docs RC 2026-12-06).
These tests mock the device probe, so they run the same with or without a GPU.
"""
from __future__ import annotations

import types
import unittest
from unittest import mock

import nornir_imageregistration.computational_lib as cl


class _FakeCudaRuntimeError(RuntimeError):
    """Stands in for ``cupy_backends.cuda.api.runtime.CUDARuntimeError`` (a RuntimeError)."""


def _fake_cupy(get_device_count: mock.Mock) -> types.SimpleNamespace:
    """Minimal ``cupy`` stand-in exposing only ``cuda.runtime.getDeviceCount``."""
    runtime = types.SimpleNamespace(getDeviceCount=get_device_count)
    return types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=runtime))


class TestDefaultCupyProbe(unittest.TestCase):
    """The import-time CuPy default is verified once, on the first backend query."""

    def _patch_state(self, *, active: cl.ComputationLib, unverified: bool, probe: mock.Mock) -> None:
        """Patch the module's backend globals for one test; restored on cleanup."""
        for name, value in (('_active_lib', active),
                            ('_default_cupy_unverified', unverified),
                            ('_cuda_device_count', None),
                            ('_cuda_device_probe_result', ''),
                            ('cp', _fake_cupy(probe))):
            patcher = mock.patch.object(cl, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_no_device_falls_back_to_numpy_with_one_warning(self):
        probe = mock.Mock(side_effect=_FakeCudaRuntimeError('cudaErrorInsufficientDriver'))
        self._patch_state(active=cl.ComputationLib.cupy, unverified=True, probe=probe)
        with self.assertLogs(cl._logger, level='WARNING') as logs:
            self.assertFalse(cl.UsingCupy())
            self.assertEqual(cl.GetActiveComputationLib(), cl.ComputationLib.numpy)
            self.assertFalse(cl.UsingCupy())
        probe.assert_called_once()
        self.assertEqual(len(logs.records), 1)
        self.assertIn('cudaErrorInsufficientDriver', logs.output[0])

    def test_zero_devices_falls_back_to_numpy(self):
        probe = mock.Mock(return_value=0)
        self._patch_state(active=cl.ComputationLib.cupy, unverified=True, probe=probe)
        with self.assertLogs(cl._logger, level='WARNING'):
            self.assertEqual(cl.GetActiveComputationLib(), cl.ComputationLib.numpy)
        probe.assert_called_once()

    def test_device_present_keeps_cupy_and_probes_once(self):
        probe = mock.Mock(return_value=1)
        self._patch_state(active=cl.ComputationLib.cupy, unverified=True, probe=probe)
        self.assertTrue(cl.UsingCupy())
        self.assertTrue(cl.UsingCupy())
        self.assertEqual(cl.GetActiveComputationLib(), cl.ComputationLib.cupy)
        probe.assert_called_once()

    def test_explicit_cupy_request_is_not_downgraded(self):
        """``NORNIR_COMPUTATIONAL_LIBRARY=cupy`` leaves the flag unset: no silent fallback."""
        probe = mock.Mock(side_effect=_FakeCudaRuntimeError('cudaErrorNoDevice'))
        self._patch_state(active=cl.ComputationLib.cupy, unverified=False, probe=probe)
        self.assertTrue(cl.UsingCupy())
        probe.assert_not_called()

    def test_explicit_numpy_choice_clears_pending_probe(self):
        probe = mock.Mock(return_value=1)
        self._patch_state(active=cl.ComputationLib.cupy, unverified=True, probe=probe)
        with mock.patch.object(cl, '_set_effective_computational_library_env'):
            cl.SetActiveComputationLib(cl.ComputationLib.numpy)
        self.assertFalse(cl.UsingCupy())
        probe.assert_not_called()


    def test_has_cuda_device_asks_runtime_once(self):
        probe = mock.Mock(side_effect=_FakeCudaRuntimeError('cudaErrorNoDevice'))
        self._patch_state(active=cl.ComputationLib.numpy, unverified=False, probe=probe)
        self.assertFalse(cl.HasCudaDevice())
        self.assertFalse(cl.HasCudaDevice())
        probe.assert_called_once()


class TestFailedRuntimeProbeStaysFailed(unittest.TestCase):
    """After a failed CuPy runtime probe, asking for CuPy again must not switch to CuPy."""

    def test_second_cupy_request_after_failed_probe_stays_numpy(self):
        probe = mock.Mock(side_effect=_FakeCudaRuntimeError('cudaErrorNoDevice'))
        patches = {
            '_has_cupy': True, 'cp': _fake_cupy(probe), '_active_lib': cl.ComputationLib.numpy,
            '_cupy_runtime_probed': False, '_cupy_runtime_ok': False,
            '_default_cupy_unverified': False, '_cuda_runtime_preloaded': True,
        }
        for name, value in patches.items():
            patcher = mock.patch.object(cl, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in ('_ensure_cuda_toolkit_env', '_preload_cuda_runtime_libs',
                     '_set_effective_computational_library_env'):
            patcher = mock.patch.object(cl, name)
            patcher.start()
            self.addCleanup(patcher.stop)

        with self.assertLogs(cl._logger, level='WARNING'):
            cl.SetActiveComputationLib(cl.ComputationLib.cupy)
        self.assertFalse(cl.UsingCupy())
        with self.assertLogs(cl._logger, level='WARNING'):
            cl.SetActiveComputationLib(cl.ComputationLib.cupy)
        self.assertFalse(cl.UsingCupy())


if __name__ == '__main__':
    unittest.main()
