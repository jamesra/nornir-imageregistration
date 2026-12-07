'''
Created on Mar 25, 2013

@author: u0490822
'''
import pytest
import unittest
import os

from pylab import *

import nornir_imageregistration.core as core
import nornir_imageregistration.phasecorrelation

try:
    import setup_imagetest
except (ImportError, ModuleNotFoundError):
    from . import setup_imagetest

pytestmark = pytest.mark.needs_data  # reads the TESTINPUTPATH corpus; skips without it


class TestImageAlign(setup_imagetest.ImageTestBase):

    def setUp(self):
        super(TestImageAlign, self).setUp()

        self.FixedImagePath = os.path.join(self.ImportedDataPath, "Fixed.png")
        self.assertTrue(os.path.exists(self.FixedImagePath), "Missing test input " + self.FixedImagePath)

        self.FixedImage = imread(self.FixedImagePath)
        self.assertIsNotNone(self.FixedImage)

        self.PaddedFixedImage = nornir_imageregistration.phasecorrelation.pad_image_for_phase_correlation(
            self.FixedImage)
        self.assertIsNotNone(self.PaddedFixedImage)

    def testPhaseCorrelationToSelf(self):
        '''Align an image to itself and make sure the result is a zero offset'''
        WarpedImagePath = self.FixedImagePath

        WarpedImage = imread(WarpedImagePath)
        self.assertIsNotNone(WarpedImage)

        PaddedWarpedImage = nornir_imageregistration.phasecorrelation.pad_image_for_phase_correlation(WarpedImage)
        self.assertIsNotNone(PaddedWarpedImage)

        record = nornir_imageregistration.phasecorrelation.find_offset(self.PaddedFixedImage, PaddedWarpedImage,
                                                                       target_shape=self.FixedImage.shape,
                                                                       source_shape=WarpedImage.shape)
        self.assertIsNotNone(record)

        self.assertEqual(record.angle, 0.0)
        self.assertEqual(record.flippedud, False)
        self.assertAlmostEqual(record.peak[0], 0,
                               msg="Expected X offset is zero when aligning image to self: %s" % str(record), delta=1)
        self.assertAlmostEqual(record.peak[1], 0,
                               msg="Expected Y offset is zero when aligning image to self: %s" % str(record), delta=1)

    def testPhaseCorrelationToOffsetself(self):
        '''Align an image to an identical image with fixed offset and make sure the result matches the offset'''
        WarpedImagePath = os.path.join(self.ImportedDataPath, "Moving.png")
        self.assertTrue(os.path.exists(WarpedImagePath), "Missing test input")

        WarpedImage = imread(WarpedImagePath)
        self.assertIsNotNone(WarpedImage)

        PaddedWarpedImage = nornir_imageregistration.phasecorrelation.pad_image_for_phase_correlation(WarpedImage)
        self.assertIsNotNone(PaddedWarpedImage)

        record = nornir_imageregistration.phasecorrelation.find_offset(self.PaddedFixedImage, PaddedWarpedImage,
                                                                       target_shape=self.FixedImage.shape,
                                                                       source_shape=WarpedImage.shape)
        self.assertIsNotNone(record)

        self.assertEqual(record.angle, 0.0)
        self.assertEqual(record.flippedud, False)
        self.assertAlmostEqual(record.peak[0], 88.5,
                               msg="Expected Y offset is zero when aligning image to self: %s" % str(record), delta=1.0)
        self.assertAlmostEqual(record.peak[1], 107,
                               msg="Expected X offset is zero when aligning image to self: %s" % str(record), delta=1.0)

    def test_phase_correlation_constant_images_no_divide_exception(self):
        """Constant images should return a finite record without divide warnings."""
        fixed = np.zeros((64, 64), dtype=np.float32)
        moving = np.zeros((64, 64), dtype=np.float32)

        fixed_padded = nornir_imageregistration.phasecorrelation.pad_image_for_phase_correlation(fixed)
        moving_padded = nornir_imageregistration.phasecorrelation.pad_image_for_phase_correlation(moving)

        record = nornir_imageregistration.phasecorrelation.find_offset(
            fixed_padded,
            moving_padded,
            target_shape=fixed.shape,
            source_shape=moving.shape)

        self.assertIsNotNone(record)
        self.assertTrue(np.isfinite(record.weight))


class testPhaseCorrelationToOffset(setup_imagetest.ImageTestBase):

    def test_Brandeis(self):
        '''Test TEM images captured on a different scope than the Moran Eye Center JEOL'''
        FixedImagePath = os.path.join(self.ImportedDataPath, "B030.png")
        self.assertTrue(os.path.exists(FixedImagePath), "Missing test input")

        WarpedImagePath = os.path.join(self.ImportedDataPath, "B029.png")
        self.assertTrue(os.path.exists(WarpedImagePath), "Missing test input")

        FixedImage = imread(FixedImagePath)
        self.assertIsNotNone(FixedImage)

        PaddedFixedImage = nornir_imageregistration.phasecorrelation.pad_image_for_phase_correlation(FixedImage)
        self.assertIsNotNone(PaddedFixedImage)

        WarpedImage = imread(WarpedImagePath)
        self.assertIsNotNone(WarpedImage)

        PaddedWarpedImage = nornir_imageregistration.phasecorrelation.pad_image_for_phase_correlation(WarpedImage)
        self.assertIsNotNone(PaddedWarpedImage)

        record = nornir_imageregistration.phasecorrelation.find_offset(PaddedFixedImage, PaddedWarpedImage,
                                                                       target_shape=FixedImage.shape,
                                                                       source_shape=WarpedImage.shape)
        self.assertIsNotNone(record)

        print(record)
        self.assertEqual(record.angle, 0.0)
        self.assertAlmostEqual(record.peak[0], 452, msg="Expected offset (452,-10): %s" % str(record), delta=1.5)
        self.assertAlmostEqual(record.peak[1], -10, msg="Expected offset (452,-10): %s" % str(record), delta=1.5)


#      
#     def test_DifficultRC2RodCellBodies(self):
#         '''These tiles do not align with the current version of the code.  When we use only the overlapping regions the do overlap correctly.'''
#         FixedImagePath = os.path.join(self.ImportedDataPath, "RC2", "0197", "563L.png")
#         self.assertTrue(os.path.exists(FixedImagePath), "Missing test input")
#  
#         WarpedImagePath = os.path.join(self.ImportedDataPath, "RC2", "0197", "578R.png")
#         self.assertTrue(os.path.exists(WarpedImagePath), "Missing test input")
#  
#         FixedImage = core.LoadImage(FixedImagePath)
#          
#         self.assertIsNotNone(FixedImage)
#  
#         PaddedFixedImage = core.pad_image_for_phase_correlation(FixedImage)
#         self.assertIsNotNone(PaddedFixedImage)
#  
#         WarpedImage = core.LoadImage(WarpedImagePath)
#         self.assertIsNotNone(WarpedImage)
#  
#         PaddedWarpedImage = core.pad_image_for_phase_correlation(WarpedImage)
#         self.assertIsNotNone(PaddedWarpedImage)
#  
#         record = core.FindOffset(PaddedFixedImage, PaddedWarpedImage)
#         self.assertIsNotNone(record)    
#  
#         self.assertEqual(record.angle, 0.0)
#         self.assertAlmostEqual(record.peak[0], 0, msg="Expected offset (0, -897.5): %s" % str(record), delta=1.5)
#         self.assertAlmostEqual(record.peak[1], -897.5, msg="Expected offset (0, -897.5): %s" % str(record), delta=1.5)

if __name__ == "__main__":
    # import sys;sys.argv = ['', 'Test.testName']
    unittest.main()
