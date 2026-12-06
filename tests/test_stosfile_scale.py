"""StosFile.Scale on rigid transforms and on files whose name carries no downsample."""
from __future__ import annotations

import os
import tempfile
import unittest

import nornir_imageregistration
import numpy as np
from nornir_imageregistration.files.stosfile import StosFile
from nornir_imageregistration.transforms.rigid import (
    CenteredSimilarity2DTransform,
    Rigid,
    RigidTranslation,
)

# A rigid pair as StosBrute writes it (fixture 690-691_ctrl-TEM_Blob_map-TEM_Blob.stos).
_RIGID_TRANSFORM = ("Rigid2DTransform_double_2_2 vp 3 -1.4189526818713902 -48.21046598699593 6.315365945435531 "
                    "fp 2 242.0 241.0")


def _write_stos(path: str, transform: str) -> None:
    lines = [r'C:\images\0691_TEM_Leveled.png', r'C:\images\0690_TEM_Leveled.png', '0', '0',
             '1 1 484 484', '1 1 484 482', transform]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


class TestStosFileScale(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _path(self, name: str, transform: str) -> str:
        path = os.path.join(self._tmp.name, name)
        _write_stos(path, transform)
        return path

    def test_rigid_stos_scales(self) -> None:
        """A rigid .stos scaled by 2 doubles its offset and centre; the angle stays."""
        stos = StosFile.Load(self._path('690-691_ctrl-TEM_Blob_map-TEM_Blob.stos', _RIGID_TRANSFORM))
        assert stos.Transform is not None
        original = nornir_imageregistration.transforms.LoadTransform(stos.Transform, pixelSpacing=1)
        stos.Scale(2.0)
        assert stos.Transform is not None
        scaled = nornir_imageregistration.transforms.LoadTransform(stos.Transform, pixelSpacing=1)
        assert isinstance(original, Rigid) and isinstance(scaled, Rigid)
        self.assertAlmostEqual(scaled.angle, original.angle)
        np.testing.assert_allclose(scaled.target_offset, original.target_offset * 2, rtol=1e-6)
        np.testing.assert_allclose(scaled.source_space_center_of_rotation,
                                   original.source_space_center_of_rotation * 2, rtol=1e-6)
        self.assertEqual(stos.MappedImageDim, [2.0, 2.0, 968.0, 964.0])

    def test_scale_without_downsample_in_name(self) -> None:
        """Most .stos names carry no downsample token; Scale must not fail on the unknown downsample."""
        for resolve_paths in (True, False):
            with self.subTest(resolve_paths=resolve_paths):
                stos = StosFile.Load(self._path('690-691_ctrl-TEM_Blob_map-TEM_Blob.stos', _RIGID_TRANSFORM),
                                     resolve_paths=resolve_paths)
                self.assertIsNone(stos.Downsample)
                stos.Scale(0.5)
                self.assertIsNone(stos.Downsample)

    def test_scale_updates_known_downsample(self) -> None:
        """Coordinates scaled by 2 are a downsample half as large, as ChangeStosGridPixelSpacing sets it."""
        stos = StosFile.Load(self._path('690-691_ctrl-TEM_Blob_map-TEM_Blob_8.stos', _RIGID_TRANSFORM))
        self.assertEqual(stos.Downsample, 8)
        stos.Scale(2.0)
        self.assertEqual(stos.Downsample, 4)

    def test_downsample_setter_after_scale(self) -> None:
        """Scale then the Downsample setter must land on the same coordinates as the setter alone."""
        path = self._path('690-691_ctrl-TEM_Blob_map-TEM_Blob_8.stos', _RIGID_TRANSFORM)
        direct = StosFile.Load(path)
        direct.Downsample = 2
        stepped = StosFile.Load(path)
        stepped.Scale(2.0)
        stepped.Downsample = 2
        self.assertEqual(stepped.Transform, direct.Transform)
        self.assertEqual(stepped.MappedImageDim, direct.MappedImageDim)


class TestScaleParameterName(unittest.TestCase):
    """ITransformScaling.Scale names its parameter ``scalar``; every rigid class must accept it."""

    def test_rigid_family_accepts_scalar_keyword(self) -> None:
        for transform in (RigidTranslation(target_offset=(10.0, 20.0)),
                          Rigid(target_offset=(10.0, 20.0), source_rotation_center=(1.0, 2.0), angle=0.1),
                          CenteredSimilarity2DTransform(target_offset=(10.0, 20.0), source_rotation_center=(1.0, 2.0),
                                                        angle=0.1, scalar=1.5)):
            with self.subTest(type=type(transform).__name__):
                transform.Scale(scalar=2.0)
                np.testing.assert_allclose(transform.target_offset, (20.0, 40.0))


if __name__ == '__main__':
    unittest.main()
