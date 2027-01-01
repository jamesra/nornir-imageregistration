'''
Created on Apr 3, 2013

@author: u0490822
'''
import os
import unittest

import numpy as np
import pytest

# Check if cupy is available, and if it is not import thunks that refer to scipy/numpy
try:
    import cupy as cp
    import cupyx

    init_context = cp.zeros((64, 64))  # Attempt to initialize CUDA context if we get this far
except ModuleNotFoundError:
    import nornir_imageregistration.cupy_thunk as cp
    import nornir_imageregistration.cupyx_thunk as cupyx
except ImportError:
    import nornir_imageregistration.cupy_thunk as cp
    import nornir_imageregistration.cupyx_thunk as cupyx
except Exception:  # noqa: BLE001
    # CuPy imports but no CUDA device answers (cudaErrorNoDevice / InsufficientDriver): this
    # raised at import and stopped collection. Same fallback as test_local_distortion.py.
    import nornir_imageregistration.cupy_thunk as cp
    import nornir_imageregistration.cupyx_thunk as cupyx

import scipy

import nornir_imageregistration
from nornir_imageregistration import AlignmentRecord
import nornir_imageregistration.assemble as assemble
import setup_imagetest

pytestmark = pytest.mark.needs_data  # reads the TESTINPUTPATH corpus; skips without it


def ShowComparison(*args, **kwargs):
    return nornir_imageregistration.ShowGrayscale(*args, **kwargs)


class TestAssemble(setup_imagetest.ImageTestBase):

    def setUp(self):
        super(TestAssemble, self).setUp()
        self.WarpedImagePath = os.path.join(self.ImportedDataPath,
                                            "0017_TEM_Leveled_image__feabinary_Cel64_Mes8_sp4_Mes8.png")
        self.FixedImagePath = os.path.join(self.ImportedDataPath,
                                           "mini_TEM_Leveled_image__feabinary_Cel64_Mes8_sp4_Mes8.png")

    def test_TransformImageIdentity(self):
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)
        # Too small to require more than one tile
        self.CallTransformImage(imageDim=10)

        # Large enough to require more than one tile
        self.CallTransformImage(imageDim=4097)

    def test_TransformImageIdentity_GPU(self):
        if not nornir_imageregistration.HasCudaDevice():
            self.skipTest('needs a CUDA device')
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)
        # Too small to require more than one tile
        self.CallTransformImage(imageDim=10)

        # Large enough to require more than one tile
        self.CallTransformImage(imageDim=4097)

    def CallTransformImage(self, imageDim):
        Height = int(imageDim)
        Width = int(np.round(imageDim / 2))

        identity_transform = nornir_imageregistration.transforms.triangulation.Triangulation(np.array([[0, 0, 0, 0],
                                                                                                       [Height, 0,
                                                                                                        Height, 0],
                                                                                                       [0, Width, 0,
                                                                                                        Width],
                                                                                                       [Height, Width,
                                                                                                        Height,
                                                                                                        Width]]))

        warpedImage = np.ones([Height, Width])

        outputImage = assemble.TransformImage(identity_transform, np.array([Height, Width]), warpedImage,
                                              CropUndefined=False)
        self.assertIsNotNone(outputImage, msg="No image produced by TransformImage")
        self.assertEqual(outputImage.shape[0], Height, msg="Output image height should match")
        self.assertEqual(outputImage.shape[1], Width, msg="Output image width should match")

    def test_SourceImageToTargetSpace_Translate(self):
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)
        self.SourceImageToTargetSpace_Translate()

    def test_SourceImageToTargetSpace_Translate_GPU(self):
        if not nornir_imageregistration.HasCudaDevice():
            self.skipTest('needs a CUDA device')
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)
        self.SourceImageToTargetSpace_Translate()

    def SourceImageToTargetSpace_Translate(self):
        angle = 0
        arecord = AlignmentRecord(peak=(50, 100), weight=100, angle=angle)

        (fixedImage, warpedImage, transformedImage) = self.Run_SourceImageToTargetSpaceTransform(self.WarpedImagePath,
                                                                                                 self.WarpedImagePath,
                                                                                                 arecord)

        nornir_imageregistration.SaveImage("C:\\Temp\\17Translate.png",
                                           transformedImage.get() if nornir_imageregistration.UsingCupy() else transformedImage,
                                           bpp=8)
        # self.assertTrue(ShowComparison([fixedImage, transformedImage], title="Image should be translated +100x,+50y but not rotated.", PassFail=True, image_titles=('Original', 'Translated')))

        # delta = fixedImage[1:64, 1:64] - transformedImage
        # self.assertTrue((delta < 0.01).all())

    def test_SourceImageToTargetSpace_RotateTransform(self):
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)
        self.SourceImageToTargetSpace_RotateTransform()

    def test_SourceImageToTargetSpace_RotateTransform_GPU(self):
        if not nornir_imageregistration.HasCudaDevice():
            self.skipTest('needs a CUDA device')
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)
        self.SourceImageToTargetSpace_RotateTransform()

    def SourceImageToTargetSpace_RotateTransform(self):
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)
        angle = 30
        arecord = AlignmentRecord(peak=(0, 0), weight=100, angle=angle)

        (fixedImage, warpedImage, transformedImage) = self.Run_SourceImageToTargetSpaceTransform(self.WarpedImagePath,
                                                                                                 self.WarpedImagePath,
                                                                                                 arecord)

        nornir_imageregistration.SaveImage("C:\\Temp\\17Rotate.png",
                                           transformedImage.get() if nornir_imageregistration.UsingCupy() else transformedImage,
                                           bpp=8)

        rotatedWarpedA = scipy.ndimage.rotate(warpedImage.astype(np.float32, copy=False), angle=angle, reshape=False)
        rotatedWarpedB = scipy.ndimage.rotate(warpedImage.astype(np.float32, copy=False), angle=-angle, reshape=False)

        # self.assertTrue(ShowComparison(((fixedImage, transformedImage), (rotatedWarpedA, rotatedWarpedB)),
        #                                title="Rotate transform should match scipy.interpolate.rotate result", PassFail=True,
        #                                image_titles=(('Target', 'My Transform'),('SciPy ', 'SciPy negated angle'))))
        #
        # delta = fixedImage[512:544, 512:544] - rotatedWarped
        # self.assertTrue((delta < 0.01).all())

    def test_SourceImageToTargetSpace_IdentityTransform(self):
        arecord = AlignmentRecord(peak=(0, 0), weight=100, angle=0.0)

        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)

        (fixedImage, warpedImage, transformedImage) = self.Run_SourceImageToTargetSpaceTransform(self.WarpedImagePath,
                                                                                                 self.WarpedImagePath,
                                                                                                 arecord,
                                                                                                 (0, 0),
                                                                                                 (64, 64))

        # nornir_imageregistration.SaveImage("C:\\Temp\\17.png", transformedImage)

        delta = fixedImage[0:64, 0:64] - transformedImage

        # nornir_imageregistration.ShowGrayscale([fixedImage[0:64, 0:64], transformedImage, delta])
        self.assertTrue((delta < 0.01).all())

    def test_SourceImageToTargetSpace_IdentityTransform_GPU(self):
        '''Transform an image with the identity transform and ensure the output matches the input'''
        if not nornir_imageregistration.HasCudaDevice():
            self.skipTest('needs a CUDA device')

        arecord = AlignmentRecord(peak=(0, 0), weight=100, angle=0.0)

        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)

        (fixedImage, warpedImage, transformedImage) = self.Run_SourceImageToTargetSpaceTransform(
            self.WarpedImagePath,
            self.WarpedImagePath,
            arecord,
            (0, 0),
            (64, 64))

        # nornir_imageregistration.SaveImage("C:\\Temp\\17.png", transformedImage)

        delta = fixedImage[0:64, 0:64] - transformedImage

        # nornir_imageregistration.ShowGrayscale([fixedImage[0:64, 0:64], transformedImage, delta])
        self.assertTrue((delta < 0.01).all())

    def test_SourceImageToTargetSpace(self):
        arecord = AlignmentRecord(peak=(22, -4), weight=100, angle=-132.0)

        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)

        (fixedImage, warpedImage, transformedImage) = self.Run_SourceImageToTargetSpaceTransform(self.FixedImagePath,
                                                                                                 self.WarpedImagePath,
                                                                                                 arecord)

        nornir_imageregistration.SaveImage(os.path.join(self.VolumeDir, "test_warpedImageToFixedSpace.png"),
                                           transformedImage, bpp=8)

    def test_SourceImageToTargetSpace_GPU(self):
        if not nornir_imageregistration.HasCudaDevice():
            self.skipTest('needs a CUDA device')
        arecord = AlignmentRecord(peak=(22, -4), weight=100, angle=-132.0)

        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)

        (fixedImage, warpedImage, transformedImage) = self.Run_SourceImageToTargetSpaceTransform(
            self.FixedImagePath,
            self.WarpedImagePath,
            arecord)
        nornir_imageregistration.SaveImage(os.path.join(self.VolumeDir, "test_warpedImageToFixedSpace.png"),
                                           transformedImage.get(), bpp=8)

    def test_distance_warp_preserves_zbuffer_cval(self):
        """Distance sentinel cval must survive warp for z-buffer compositing."""
        from nornir_imageregistration.distance import CreateDistanceImage
        from nornir_imageregistration.transforms.rigid import Rigid

        dist = CreateDistanceImage((64, 64), dtype=np.float32)
        high_cval = float(np.sum(dist.shape) * 32.0)
        transform = Rigid(target_offset=(0.0, 0.0))

        for lib in (nornir_imageregistration.ComputationLib.numpy,):
            backends = [lib]
            if nornir_imageregistration.HasCudaDevice():
                backends.append(nornir_imageregistration.ComputationLib.cupy)
            for backend in backends:
                with self.subTest(backend=backend.name):
                    nornir_imageregistration.SetActiveComputationLib(backend)
                    warped = assemble.SourceImageToTargetSpace(
                        transform, dist,
                        output_botleft=(0, 0),
                        output_area=(128, 128),
                        cval=high_cval,
                        extrapolate=True,
                    )
                    if hasattr(warped, 'get'):
                        warped = warped.get()
                    warped = np.asarray(warped)
                    self.assertGreater(
                        int(np.sum(np.isclose(warped, high_cval))),
                        0,
                        f"{backend.name}: distance cval sentinel was clipped away",
                    )

    def Run_SourceImageToTargetSpaceTransform(self, FixedImagePath: str,
                                              WarpedImagePath: str,
                                              alignment_record: AlignmentRecord,
                                              output_botleft=None,
                                              output_area=None):
        self.assertTrue(os.path.exists(WarpedImagePath), "Missing test input")
        self.assertTrue(os.path.exists(FixedImagePath), "Missing test input")

        fixedImage = nornir_imageregistration.LoadImage(FixedImagePath)
        warpedImage = nornir_imageregistration.LoadImage(WarpedImagePath)

        transform = alignment_record.ToImageTransform(source_image_shape=warpedImage.shape,
                                                      target_image_shape=fixedImage.shape)
        transformedImage = assemble.SourceImageToTargetSpace(transform,
                                                             warpedImage,
                                                             output_botleft=output_botleft,
                                                             output_area=output_area)
        return fixedImage, warpedImage, transformedImage


class TestStosFixedMovingAssemble(setup_imagetest.ImageTestBase):
    '''Runs assemble on the same fixed.png, moving.png images using different transform files'''

    def setUp(self):
        super(TestStosFixedMovingAssemble, self).setUp()

        self.WarpedImagePath = os.path.join(self.ImportedDataPath, "Moving.png")
        self.assertTrue(os.path.exists(self.WarpedImagePath), "Missing test input")

        self.FixedImagePath = os.path.join(self.ImportedDataPath, "Fixed.png")
        self.assertTrue(os.path.exists(self.FixedImagePath), "Missing test input")

    def RunStosAssemble(self, stosFullPath):
        OutputPath = os.path.join(self.VolumeDir, "test_StosAssemble.png")

        warpedImage = assemble.TransformStos(stosFullPath, OutputPath, self.FixedImagePath, self.WarpedImagePath)
        self.assertIsNotNone(warpedImage)

        self.assertTrue(os.path.exists(OutputPath), "RegisteredImage does not exist")

        self.assertEqual(nornir_imageregistration.GetImageSize(self.FixedImagePath)[0],
                         nornir_imageregistration.GetImageSize(OutputPath)[0])
        self.assertEqual(nornir_imageregistration.GetImageSize(self.FixedImagePath)[1],
                         nornir_imageregistration.GetImageSize(OutputPath)[1])

    def test_GridStosAssemble(self):
        stosFullPath = os.path.join(self.ImportedDataPath, "..", "Transforms", "FixedMoving_Grid.stos")
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)
        self.RunStosAssemble(stosFullPath)

    def test_GridStosAssemble_GPU(self):
        if not nornir_imageregistration.HasCudaDevice():
            self.skipTest('needs a CUDA device')
        stosFullPath = os.path.join(self.ImportedDataPath, "..", "Transforms", "FixedMoving_Grid.stos")
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)
        self.RunStosAssemble(stosFullPath)

    def test_MeshStosAssemble(self):
        stosFullPath = os.path.join(self.ImportedDataPath, "..", "Transforms", "FixedMoving_Mesh.stos")
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)
        self.RunStosAssemble(stosFullPath)

    def test_MeshStosAssemble_GPU(self):
        if not nornir_imageregistration.HasCudaDevice():
            self.skipTest('needs a CUDA device')
        stosFullPath = os.path.join(self.ImportedDataPath, "..", "Transforms", "FixedMoving_Mesh.stos")
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)
        self.RunStosAssemble(stosFullPath)


if __name__ == "__main__":
    # import sys;sys.argv = ['', 'Test.test_warpedImageToFixedSpace']
    unittest.main()
