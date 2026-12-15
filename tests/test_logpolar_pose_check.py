"""A finished log-polar pose with a low masked NCC is checked by a brute-force sweep (James, q001990).

On the RC2 IDoc test pair 696 -> 695 log polar picks about 0 deg (174 deg flipped) with a confident angle peak, so
its ambiguity fallback never runs; the true rotation is about -97 deg (263 deg). See fixtures/idoc_696_695.
"""

from __future__ import annotations

import logging
import os

import nornir_imageregistration
import nornir_imageregistration.stos_brute as stos_brute
from nornir_imageregistration.settings import SliceToSliceMethod

_FIXTURE = os.path.join(os.path.dirname(__file__), 'fixtures', 'idoc_696_695')


def _path(section: int, filter_name: str) -> str:
    return os.path.join(_FIXTURE, f'{section:04d}', 'TEM', filter_name, 'Images', '016',
                        f'{section:04d}_TEM_{filter_name}.png')


def _register_696_onto_695() -> nornir_imageregistration.AlignmentRecord:
    nornir_imageregistration.seed_random_data(0)
    return stos_brute.SliceToSliceRigidRegistration(
        target_image=_path(695, 'Blob'), source_image=_path(696, 'Blob'),
        target_mask=_path(695, 'Mask'), source_mask=_path(696, 'Mask'),
        method=SliceToSliceMethod.LogPolar, TestFlip=True,
        MinOverlap=stos_brute.LOGPOLAR_PIPELINE_MIN_OVERLAP,
        LargestDimension=stos_brute.LOGPOLAR_PIPELINE_LARGEST_DIMENSION)


def _angle_error(angle: float, expected: float) -> float:
    return abs((angle - expected + 180.0) % 360.0 - 180.0)


def test_a_wrong_but_confident_log_polar_angle_is_replaced_by_the_brute_force_pose(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger='nornir_imageregistration.stos_brute'):
        record = _register_696_onto_695()
    assert any('brute-force sweep chose' in m for m in caplog.messages), caplog.messages
    assert not record.flippedud
    assert _angle_error(float(record.angle), -97.0) < 5.0, record.angle


def test_with_the_check_off_log_polar_keeps_its_wrong_pose(monkeypatch) -> None:
    """The pair still fails without the check, so the test above covers it (not a lucky log-polar run)."""
    monkeypatch.setattr(stos_brute, 'LOGPOLAR_POSE_MIN_NCC', float('-inf'))
    record = _register_696_onto_695()
    assert record.flippedud or _angle_error(float(record.angle), -97.0) > 30.0, record.angle
