"""An empty AngleSearchRange means no range, as -AngleRange "" does on the command line (Docs RC, 2026-12-07)."""

from __future__ import annotations

import numpy as np
import pytest

from nornir_imageregistration import stos_brute
from nornir_imageregistration.settings import SliceToSliceMethod

_DEFAULT_ANGLES = set(map(float, range(0, 358, 2)))


def _searched_angles(monkeypatch: pytest.MonkeyPatch, angle_range) -> set[float]:
    """The angles SliceToSliceRigidRegistration hands to the search for *angle_range*."""
    captured = {}

    def _capture(*args, **kwargs):
        captured['settings'] = kwargs.get('settings', args[2] if len(args) > 2 else None)
        return None

    monkeypatch.setattr(stos_brute, 'SliceToSliceRigidRegistrationWithPreprocessedImages', _capture)
    image = np.random.default_rng(0).random((64, 64), dtype=np.float32)
    stos_brute.SliceToSliceRigidRegistration(image, image, AngleSearchRange=angle_range,
                                             method=SliceToSliceMethod.BruteForce, estimate_angle=False)
    return set(captured['settings'].angles)


@pytest.mark.parametrize('angle_range', ['', [], ()])
def test_an_empty_range_searches_the_default_angles(monkeypatch, angle_range):
    assert _searched_angles(monkeypatch, angle_range) == _DEFAULT_ANGLES


def test_none_searches_the_default_angles(monkeypatch):
    assert _searched_angles(monkeypatch, None) == _DEFAULT_ANGLES


def test_an_explicit_range_is_kept(monkeypatch):
    assert _searched_angles(monkeypatch, [-10.0, 0.0, 10.0]) == {-10.0, 0.0, 10.0}
