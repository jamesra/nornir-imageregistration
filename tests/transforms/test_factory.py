"""
Created on Apr 1, 2013

@author: u0490822
"""
import pytest
import math
import os
import unittest

import numpy as np
import numpy.testing

import nornir_imageregistration
import nornir_imageregistration.core as core
import nornir_imageregistration.mosaic as mosaic
import nornir_imageregistration.spatial as spatial
from nornir_imageregistration.transforms.base import IControlPoints, \
    IDiscreteTransform, ITransform
import nornir_imageregistration.transforms.factory as factory
from nornir_imageregistration.transforms.rigid import Rigid, RigidTranslation
import setup_imagetest

tau = math.pi * 2.0


class TestMath(unittest.TestCase):

    def ValidateCornersMatchRectangle(self, points, rectangle):
        # self.assertTrue((rectangle.BottomLeft == points[0, :]).all(), "Bottom Left coordinate incorrect")
        # self.assertTrue((rectangle.TopLeft == points[1, :]).all(), "Top Left coordinate incorrect")
        # self.assertTrue((rectangle.BottomRight == points[2, :]).all(), "Bottom Right coordinate incorrect")
        # self.assertTrue((rectangle.TopRight == points[3, :]).all(), "Top Right coordinate incorrect")

        (minY, minX, maxY, maxX) = spatial.BoundsArrayFromPoints(points)

        numpy.testing.assert_allclose(rectangle.BottomLeft, np.array([minY, minX]), atol=0.01,
                                      err_msg="Bottom Left coordinate incorrect", verbose=True)
        numpy.testing.assert_allclose(rectangle.TopLeft, np.array([maxY, minX]), atol=0.01,
                                      err_msg="Top Left coordinate incorrect", verbose=True)
        numpy.testing.assert_allclose(rectangle.BottomRight, np.array([minY, maxX]), atol=0.01,
                                      err_msg="Bottom Right coordinate incorrect", verbose=True)
        numpy.testing.assert_allclose(rectangle.TopRight, np.array([maxY, maxX]), atol=0.01,
                                      err_msg="Top Right coordinate incorrect", verbose=True)

    def testGetTransformedRigidCornerPointsNoTranslateNoRotate(self):
        """Ensure that we can correctly translate and rotate points correctly"""

        Height = 128
        Width = 256

        CornerPoints = factory.GetTransformedRigidCornerPoints((Height, Width), 0, (0, 0))
        ExpectedRectangle = spatial.Rectangle.CreateFromPointAndArea((0, 0), (Height, Width))

        self.ValidateCornersMatchRectangle(CornerPoints, ExpectedRectangle)

        return

    def testGetTransformedRigidCornerPointsNoTranslateRotate(self):
        """Ensure that we can correctly translate and rotate points correctly"""

        Height = 128
        Width = 256

        # Rotate a half-turn
        CornerPoints = factory.GetTransformedRigidCornerPoints((Height, Width), tau / 2.0, (0, 0))
        ExpectedRectangle = spatial.Rectangle.CreateFromPointAndArea((0, 0), (Height, Width))
        self.ValidateCornersMatchRectangle(CornerPoints, ExpectedRectangle)

        # Rotate a quarter-turn
        CornerPoints = factory.GetTransformedRigidCornerPoints((Height, Width), tau / 4.0, (0, 0))
        p = ((-Width / 2.0) + (Height / 2.0), (-Height / 2.0) + (Width / 2.0))
        ExpectedRectangle = spatial.Rectangle.CreateFromPointAndArea(p, (Width, Height))
        self.ValidateCornersMatchRectangle(CornerPoints, ExpectedRectangle)

        return


@pytest.mark.needs_data
class TestIO(setup_imagetest.TransformTestBase):

    @property
    def TestName(self):
        return "PMG1"

    def testTransformIO(self):
        mfiles = self.GetMosaicFiles()

        for mfile in mfiles:
            print(f'*** Testing {mfile} ***')
            mosaicObj = mosaic.Mosaic.LoadFromMosaicFile(mfile)

            (imagePath, transform) = list(mosaicObj.ImageToTransform.items())[0]

            imageFullPath = os.path.join(self.GetTileFullPath(), imagePath)

            # Load the first image and transform
            (height, width) = core.GetImageSize(imageFullPath)

            self.LoadSaveTransform(transform)

            if isinstance(transform, IDiscreteTransform):
                MappedBounds = transform.MappedBoundingBox

                imageBoundRect = spatial.Rectangle.CreateFromPointAndArea((0, 0), (height, width))

                mappedBoundRect = spatial.Rectangle.CreateFromBounds(MappedBounds)

                self.assertTrue(spatial.Rectangle.contains(MappedBounds, imageBoundRect),
                                "Mapped points should fall inside the image mapped for mosaic files")

                self.assertGreaterEqual(imageBoundRect.Width, mappedBoundRect.Width)
                self.assertGreaterEqual(imageBoundRect.Height, mappedBoundRect.Height)

    def LoadSaveTransform(self, transform: ITransform):

        ref_source_points = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        ref_target_points = nornir_imageregistration.EnsureNumpyArray(transform.Transform(ref_source_points))

        transformString = factory.TransformToIRToolsString(transform)

        loadedTransform = factory.LoadTransform(transformString)

        reloaded_target_points = nornir_imageregistration.EnsureNumpyArray(
            loadedTransform.Transform(ref_source_points))

        if isinstance(transform, IControlPoints):
            self.assertTrue(isinstance(loadedTransform, IControlPoints),
                            "Loaded transform must have same interface as saved transform")
            pointMatch = np.allclose(
                nornir_imageregistration.EnsureNumpyArray(transform.points),
                nornir_imageregistration.EnsureNumpyArray(loadedTransform.points),
                atol=0.1,
            )
            self.assertTrue(pointMatch, f"Converting transform to string and back alters transform: {transformString}")

        if isinstance(transform, IDiscreteTransform):
            self.assertTrue(isinstance(loadedTransform, IDiscreteTransform),
                            "Loaded transform must have same interface as saved transform")
            self.assertTrue(
                np.allclose(
                    nornir_imageregistration.EnsureNumpyArray(transform.FixedBoundingBox.ToArray()),
                    nornir_imageregistration.EnsureNumpyArray(loadedTransform.FixedBoundingBox.ToArray()),
                    rtol=1e-04,
                ),
                "Fixed bounding box should match after converting transform to string and back")
            self.assertTrue(
                np.allclose(
                    nornir_imageregistration.EnsureNumpyArray(transform.MappedBoundingBox.ToArray()),
                    nornir_imageregistration.EnsureNumpyArray(loadedTransform.MappedBoundingBox.ToArray()),
                    rtol=1e-04,
                ),
                "Mapped bounding box should match after converting transform to string and back")

        if isinstance(transform, RigidTranslation):
            self.assertTrue(isinstance(loadedTransform, RigidTranslation),
                            "Loaded transform must have same interface as saved transform")
            self.assertTrue(numpy.allclose(transform._target_offset, loadedTransform._target_offset))
            self.assertTrue(numpy.allclose(transform.angle, loadedTransform.angle))

        if isinstance(transform, Rigid):
            self.assertTrue(isinstance(loadedTransform, Rigid),
                            "Loaded transform must have same interface as saved transform")
            self.assertTrue(numpy.allclose(transform.angle, loadedTransform.angle))
            self.assertTrue(numpy.allclose(transform.source_space_center_of_rotation,
                                           loadedTransform._source_space_center_of_rotation))

        secondString = factory.TransformToIRToolsString(loadedTransform)
        self.assertTrue(secondString == transformString,
                        "Converting transform to string twice should produce identical string")

        np.testing.assert_allclose(ref_target_points, reloaded_target_points, atol=0.1,
                                   err_msg="Transformed points should be identical after loading and saving",
                                   verbose=True)


class TestGridTransformPointCount(unittest.TestCase):
    """A GridTransform must hold exactly one point per declared grid node."""

    @staticmethod
    def _grid_string(x_dim: int, y_dim: int, num_points: int) -> str:
        """ITK grid string declaring (x_dim+1)x(y_dim+1) nodes over a 100x100 image, holding num_points points."""
        vp = []
        for i in range(num_points):
            vp += [float(i % (x_dim + 1)) * 10.0, float(i // (x_dim + 1)) * 10.0]
        vp_text = ' '.join(f'{v:g}' for v in vp)
        return f"GridTransform_double_2_2 vp {len(vp)} {vp_text} fp 7 0 {y_dim} {x_dim} 0 0 100 100"

    def test_full_grid_parses(self):
        transform = factory.LoadTransform(self._grid_string(2, 2, 9), 1)
        assert isinstance(transform, IControlPoints)
        self.assertEqual(nornir_imageregistration.EnsureNumpyArray(transform.TargetPoints).shape, (9, 2))

    def test_short_grid_raises(self):
        """A short grid used to be padded with (0, 0) points, which duplicated points and broke the RBF refine."""
        with self.assertRaises(ValueError) as ctx:
            factory.LoadTransform(self._grid_string(2, 2, 8), 1)
        message = str(ctx.exception)
        self.assertIn("3x3 grid (9 points", message)
        self.assertIn("holds 16 variable parameters (8 points)", message)
        self.assertIn("GridTransform_double_2_2 vp 16", message)

    def test_long_grid_raises(self):
        with self.assertRaises(ValueError) as ctx:
            factory.LoadTransform(self._grid_string(2, 2, 10), 1)
        self.assertIn("holds 20 variable parameters (10 points)", str(ctx.exception))


if __name__ == "__main__":
    # import sys;sys.argv = ['', 'Test.testName']
    unittest.main()
