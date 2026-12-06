"""Regression for #193: mapped_bbox_shape when all_same_dims=False."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import nornir_imageregistration as nir
from nornir_imageregistration.mosaic import Mosaic


class TestEnsureMappedBoundingBoxes(unittest.TestCase):
    def test_all_same_dims_false_loads_each_tile(self) -> None:
        """#193: documented all_same_dims=False must not UnboundLocalError."""
        t_a = MagicMock()
        t_a.MappedBoundingBox = None
        t_b = MagicMock()
        t_b.MappedBoundingBox = None
        mosaic = Mosaic.__new__(Mosaic)
        mosaic._ImageToTransform = {'a.png': t_a, 'b.png': t_b}

        sizes = {
            'a.png': (100, 80),
            'b.png': (50, 40),
        }

        def _size(path: str):
            return sizes[path.replace('\\', '/').split('/')[-1]]

        with patch.object(nir, 'GetImageSize', side_effect=_size) as get_size:
            mosaic.EnsureTransformsHaveMappedBoundingBoxes(1.0, r'D:\tiles', all_same_dims=False)

        self.assertEqual(get_size.call_count, 2)
        np.testing.assert_array_equal(
            np.asarray(t_a.MappedBoundingBox.Dimensions), np.array([100.0, 80.0]))
        np.testing.assert_array_equal(
            np.asarray(t_b.MappedBoundingBox.Dimensions), np.array([50.0, 40.0]))


class TestRigidMosaicBoundingBoxes(unittest.TestCase):
    """Rigid .mosaic transforms (Stage, Translated) carry no image size of their own."""

    @staticmethod
    def _rigid_mosaic() -> Mosaic:
        mosaic = Mosaic.__new__(Mosaic)
        mosaic._ImageToTransform = {
            'a.png': nir.transforms.RigidTranslation(target_offset=(0, 0)),
            'b.png': nir.transforms.RigidTranslation(target_offset=(90, -20)),
        }
        return mosaic

    def test_fixed_bounding_box_without_image_sizes_raises(self) -> None:
        """Without images or mapped boxes the extent is unknown, so this stays an error."""
        with self.assertRaises(ValueError):
            _ = self._rigid_mosaic().FixedBoundingBox

    def test_ensure_mapped_boxes_then_fixed_bounding_box(self) -> None:
        """EnsureTransformsHaveMappedBoundingBoxes must accept rigid transforms and FixedBoundingBox use the result."""
        mosaic = self._rigid_mosaic()
        # Images at downsample 2 (image_scale 0.5): 50x40 pixels on disk are 100x80 at full resolution.
        with patch.object(nir, 'GetImageSize', return_value=(50, 40)):
            mosaic.EnsureTransformsHaveMappedBoundingBoxes(0.5, r'D:\tiles')

        for transform in mosaic.ImageToTransform.values():
            np.testing.assert_array_equal(np.asarray(transform.MappedBoundingBox.ToArray()),
                                          np.array([0.0, 0.0, 100.0, 80.0]))

        np.testing.assert_array_equal(np.asarray(mosaic.FixedBoundingBox.ToArray()),
                                      np.array([0.0, -20.0, 190.0, 80.0]))


if __name__ == '__main__':
    unittest.main()
