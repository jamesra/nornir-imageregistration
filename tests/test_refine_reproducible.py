"""A refine of the same input draws the same noise, whatever ran earlier in the process.

Docs RC (2026-12-06): a Grid16 refine of a byte-identical Grid32 pair gave different .stos files across runs. The
noise that fills masked pixels and out-of-bounds cell padding came from one generator per process that was never
reseeded per pair, so earlier pairs or pipeline stages shifted every later pair's draws: up to 0.6 px (mean 0.09 px)
of control-point displacement at downsample 16 on the tutorial pair 696-695 with cell 128 and spacing 48.
``RefineStosFile`` now seeds the generator per pair.

The test checks the generator state at the point the refine starts loading images, not the refined output: the
small fixture pair in this repo has texture strong enough that its result does not move with the noise.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

import nornir_imageregistration
from nornir_imageregistration import local_distortion_correction as ldc

_FIXTURE: str = os.path.join(
    os.path.dirname(__file__), 'fixtures', 'idoc_690_691', 'StosBrute16',
    '690-691_ctrl-TEM_Leveled_map-TEM_Leveled.stos')


class _StopRefine(Exception):
    """Raised by the patched image loader once the noise state is recorded."""


def _first_draws_of_refine(monkeypatch, tmp_path, earlier_draws: int) -> np.ndarray:
    """Draw ``earlier_draws`` values, start a refine, and return its first noise draws."""
    nornir_imageregistration.random_generator(np).standard_normal(earlier_draws)
    recorded: list[np.ndarray] = []

    def record_and_stop(*args, **kwargs):
        recorded.append(nornir_imageregistration.random_generator(np).standard_normal(8))
        raise _StopRefine()

    monkeypatch.setattr(nornir_imageregistration, 'ImagePermutationHelper', record_and_stop)
    with pytest.raises(_StopRefine):
        ldc.RefineStosFile(InputStos=_FIXTURE, OutputStosPath=str(tmp_path / 'out.stos'))
    return recorded[0]


def test_refine_noise_does_not_depend_on_earlier_draws(monkeypatch, tmp_path) -> None:
    first = _first_draws_of_refine(monkeypatch, tmp_path, earlier_draws=3)
    second = _first_draws_of_refine(monkeypatch, tmp_path, earlier_draws=1000)
    np.testing.assert_array_equal(first, second)
