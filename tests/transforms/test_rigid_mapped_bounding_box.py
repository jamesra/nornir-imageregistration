"""The mapped (source-space) bounding box is part of a rigid transform's state.

Mosaic.EnsureTransformsHaveMappedBoundingBoxes gives Stage and Translated .mosaic tiles their image
extent so tutils.FixedBoundingBox works without images. The box must survive copies and pickling
(pool workers, deep-copied mosaics) and follow every operation that changes source-space coordinates.
"""

from __future__ import annotations

import copy
import pickle
import unittest
from typing import TypeVar

import nornir_imageregistration
import nornir_imageregistration.transforms.utils as tutils
import numpy as np
from nornir_imageregistration.transforms.rigid import (
    CenteredSimilarity2DTransform,
    Rigid,
    RigidTranslation,
)

# Offset (90, -20) with a 100x80 tile: target Y 90..190, X -20..60.
_OFFSET = (90.0, -20.0)
_TILE_SHAPE = (100.0, 80.0)


def _box() -> nornir_imageregistration.Rectangle:
    return nornir_imageregistration.Rectangle.CreateFromPointAndArea((0, 0), _TILE_SHAPE)


def _rigid_family() -> list[RigidTranslation]:
    return [RigidTranslation(target_offset=_OFFSET),
            Rigid(target_offset=_OFFSET),
            CenteredSimilarity2DTransform(target_offset=_OFFSET)]


_T = TypeVar('_T', bound=RigidTranslation)


def _with_box(transform: _T) -> _T:
    transform.MappedBoundingBox = _box()
    return transform


def _box_array(transform: RigidTranslation) -> np.ndarray:
    box = transform.MappedBoundingBox
    assert box is not None
    return box.ToArray()


class TestMappedBoundingBoxState(unittest.TestCase):

    def test_default_is_none(self) -> None:
        for transform in _rigid_family():
            with self.subTest(type=type(transform).__name__):
                self.assertIsNone(transform.MappedBoundingBox)

    def test_deepcopy_keeps_box(self) -> None:
        for transform in _rigid_family():
            with self.subTest(type=type(transform).__name__):
                copied = copy.deepcopy(_with_box(transform))
                self.assertIsNotNone(copied.MappedBoundingBox)
                np.testing.assert_array_equal(_box_array(copied), [0.0, 0.0, 100.0, 80.0])
                np.testing.assert_array_equal(tutils.FixedBoundingBox([copied]).ToArray(),
                                              [90.0, -20.0, 190.0, 60.0])

    def test_pickle_keeps_box(self) -> None:
        for transform in _rigid_family():
            with self.subTest(type=type(transform).__name__):
                restored = pickle.loads(pickle.dumps(_with_box(transform)))
                self.assertIsNotNone(restored.MappedBoundingBox)
                np.testing.assert_array_equal(tutils.FixedBoundingBox([restored]).ToArray(),
                                              [90.0, -20.0, 190.0, 60.0])

    def test_shallow_copy_keeps_box(self) -> None:
        for transform in _rigid_family():
            with self.subTest(type=type(transform).__name__):
                copied = copy.copy(_with_box(transform))
                np.testing.assert_array_equal(_box_array(copied), [0.0, 0.0, 100.0, 80.0])

    def test_legacy_state_without_box_loads_as_none(self) -> None:
        """Pickles written before the box was state have no entry for it."""
        transform = RigidTranslation(target_offset=_OFFSET)
        state = transform.__getstate__()
        state.pop('_mapped_bounding_box', None)
        restored = RigidTranslation.__new__(RigidTranslation)
        restored.__setstate__(state)
        self.assertIsNone(restored.MappedBoundingBox)

    def test_itk_string_unchanged_by_box(self) -> None:
        for transform in _rigid_family():
            with self.subTest(type=type(transform).__name__):
                before = transform.ToITKString()
                self.assertEqual(before, _with_box(transform).ToITKString())


class TestMappedBoundingBoxFollowsOperations(unittest.TestCase):

    def test_scale_scales_box(self) -> None:
        """Scale changes both spaces, so the source-space extent scales with the offset."""
        for transform in _rigid_family():
            with self.subTest(type=type(transform).__name__):
                transform = _with_box(transform)
                transform.Scale(2)
                np.testing.assert_array_equal(_box_array(transform), [0.0, 0.0, 200.0, 160.0])
                np.testing.assert_array_equal(tutils.FixedBoundingBox([transform]).ToArray(),
                                              [180.0, -40.0, 380.0, 120.0])

    def test_translate_warped_moves_box(self) -> None:
        """Source points move by the offset; their target positions stay put."""
        for transform in _rigid_family():
            with self.subTest(type=type(transform).__name__):
                transform = _with_box(transform)
                fixed_before = tutils.FixedBoundingBox([transform]).ToArray()
                transform.TranslateWarped(np.array([5.0, -3.0]))
                np.testing.assert_array_equal(_box_array(transform), [5.0, -3.0, 105.0, 77.0])
                np.testing.assert_array_equal(tutils.FixedBoundingBox([transform]).ToArray(), fixed_before)

    def test_translate_fixed_keeps_box(self) -> None:
        for transform in _rigid_family():
            with self.subTest(type=type(transform).__name__):
                transform = _with_box(transform)
                transform.TranslateFixed(np.array([5.0, -3.0]))
                np.testing.assert_array_equal(_box_array(transform), [0.0, 0.0, 100.0, 80.0])
                np.testing.assert_array_equal(tutils.FixedBoundingBox([transform]).ToArray(),
                                              [95.0, -23.0, 195.0, 57.0])

    def test_scale_warped_scales_box_scale_fixed_keeps_it(self) -> None:
        transform = _with_box(CenteredSimilarity2DTransform(target_offset=(0.0, 0.0)))
        transform.ScaleWarped(0.5)
        np.testing.assert_array_equal(_box_array(transform), [0.0, 0.0, 50.0, 40.0])
        transform.ScaleFixed(0.25)
        np.testing.assert_array_equal(_box_array(transform), [0.0, 0.0, 50.0, 40.0])
        # Scaling source by 0.5 then target by 0.25 maps the tile onto a quarter-size target extent.
        np.testing.assert_allclose(tutils.FixedBoundingBox([transform]).ToArray(), [0.0, 0.0, 25.0, 20.0])


if __name__ == '__main__':
    unittest.main()
