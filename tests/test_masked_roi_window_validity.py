"""BuildMaskedAlignmentROIs computes validity only on the window each ROI reads.

The expected values come from the whole-image calculation it replaced: validity (finite and unmasked)
over the full image, then cropped (target) or warped (source). Both must agree exactly, including ROIs
that run off the image edge and a non-linear transform.
"""

from __future__ import annotations

import unittest

import numpy as np
import nornir_imageregistration
from nornir_imageregistration import local_distortion_correction as ldc
from nornir_imageregistration.transforms.meshwithrbffallback import MeshWithRBFFallback

IMAGE_SHAPE = (300, 360)
ALIGNMENT_AREA = (64, 80)


def _reference(transform, target_image, target_mask, source_image, source_mask, point, area):
    """The whole-image validity calculation the window version replaced."""
    def valid_float(image, mask):
        return (np.isfinite(image) & mask.astype(bool)).astype(np.float32)

    p = np.asarray(point, dtype=np.float64).copy()
    a = np.asarray(area, dtype=np.float64)
    p[np.mod(a, 2) > 0] += 0.5
    rect = nornir_imageregistration.Rectangle.CreateFromPointAndArea(
        point=(p[0] - a[0] / 2.0, p[1] - a[1] / 2.0), area=a)
    rect = nornir_imageregistration.Rectangle.SnapRound(rect)
    rect = nornir_imageregistration.Rectangle.change_area(rect, area, integer_origin=True)
    x0, y0 = int(rect.BottomLeft[1]), int(rect.BottomLeft[0])
    w, h = int(rect.Size[1]), int(rect.Size[0])
    target_valid = nornir_imageregistration.CropImage(valid_float(target_image, target_mask), x0, y0, w, h,
                                                      cval=0) >= ldc._MASK_VALID_MIN
    source_roi = nornir_imageregistration.assemble.SourceImageToTargetSpace(
        transform, DataToTransform=source_image, output_botleft=rect.BottomLeft, output_area=rect.Size,
        extrapolate=True, cval=np.nan)
    source_valid_f = nornir_imageregistration.assemble.SourceImageToTargetSpace(
        transform, DataToTransform=valid_float(source_image, source_mask), output_botleft=rect.BottomLeft,
        output_area=rect.Size, extrapolate=True, cval=0.0)
    source_roi = nornir_imageregistration.EnsureNumpyArray(source_roi)
    source_valid_f = nornir_imageregistration.EnsureNumpyArray(source_valid_f)
    source_valid = (source_valid_f >= ldc._MASK_VALID_MIN) & np.isfinite(source_roi)
    return nornir_imageregistration.EnsureNumpyArray(target_valid), source_roi, source_valid


class TestMaskedRoiWindowValidity(unittest.TestCase):

    def setUp(self) -> None:
        rng = np.random.default_rng(20261223)
        self.target_image = rng.random(IMAGE_SHAPE, dtype=np.float32)
        self.source_image = rng.random(IMAGE_SHAPE, dtype=np.float32)
        self.source_image[100:110, 150:170] = np.nan
        self.target_mask = np.ones(IMAGE_SHAPE, dtype=bool)
        self.target_mask[:, :40] = False
        self.source_mask = np.ones(IMAGE_SHAPE, dtype=bool)
        self.source_mask[200:260, 100:200] = False
        ys, xs = np.meshgrid(np.linspace(0, IMAGE_SHAPE[0], 5), np.linspace(0, IMAGE_SHAPE[1], 5), indexing='ij')
        target = np.column_stack((ys.ravel(), xs.ravel()))
        source = target + rng.normal(0.0, 6.0, target.shape)
        self.transform = MeshWithRBFFallback(np.hstack((target, source)))

    def test_window_validity_matches_on_the_numpy_backend(self) -> None:
        """Pyre's pool workers run on NumPy whatever the session's backend."""
        previous = nornir_imageregistration.GetActiveComputationLib()
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)
        try:
            self.test_window_validity_matches_the_whole_image_calculation()
        finally:
            nornir_imageregistration.SetActiveComputationLib(previous)

    def test_window_validity_matches_the_whole_image_calculation(self) -> None:
        # Interior, near the masked band, and off two image edges.
        for point in ((150.0, 180.0), (230.0, 150.0), (10.0, 20.0), (295.0, 355.0)):
            with self.subTest(point=point):
                target_roi, target_valid, source_roi, source_valid = ldc.BuildMaskedAlignmentROIs(
                    self.transform, self.target_image, self.target_mask, self.source_image, self.source_mask,
                    point, ALIGNMENT_AREA)
                target_valid, source_roi, source_valid = (nornir_imageregistration.EnsureNumpyArray(a) for a in
                                                          (target_valid, source_roi, source_valid))
                ref_target_valid, ref_source_roi, ref_source_valid = _reference(
                    self.transform, self.target_image, self.target_mask, self.source_image, self.source_mask,
                    point, ALIGNMENT_AREA)
                np.testing.assert_array_equal(ref_target_valid, target_valid)
                np.testing.assert_array_equal(ref_source_valid, source_valid)
                np.testing.assert_array_equal(np.isnan(ref_source_roi), np.isnan(source_roi))
                np.testing.assert_array_equal(ref_source_roi[source_valid], source_roi[source_valid])


if __name__ == '__main__':
    unittest.main()
