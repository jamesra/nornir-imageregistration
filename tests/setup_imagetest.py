'''
Created on Mar 21, 2013

@author: u0490822
'''
from abc import ABC, abstractmethod
import cProfile
import glob
import logging
import os
import shutil
from typing import AnyStr
import unittest

import numpy as np
from numpy.typing import NDArray
import six

import nornir_imageregistration
import nornir_pools
from nornir_shared.misc import SetupLogging

try:
    import cupy as cp
except ModuleNotFoundError:
    import nornir_imageregistration.cupy_thunk as cp
except ImportError:
    import nornir_imageregistration.cupy_thunk as cp

from pathlib import Path


def input_nornir_data_root() -> Path:
    """Root of the optional large repro corpus (``INPUT_NORNIR_DATA`` env)."""
    try:
        raw = os.environ["INPUT_NORNIR_DATA"]
    except KeyError as e:
        raise KeyError(
            "INPUT_NORNIR_DATA is not set. "
            "Set it to the repro corpus root (e.g. D:\\Data on Windows, /data in cursor-dev)."
        ) from e
    return Path(raw).expanduser().resolve()


def input_nornir_join(*relative: str) -> str:
    """Path under ``INPUT_NORNIR_DATA`` as a string."""
    return str(input_nornir_data_root().joinpath(*relative))


def _has_entries(path: str) -> bool:
    """True if directory *path* holds at least one entry."""
    with os.scandir(path) as entries:
        return any(True for _ in entries)


def _corpus_is_empty(root: str) -> bool:
    """True if *root* holds nothing but empty directories (an unmounted or unstaged corpus).

    CI's A-class job and an empty container mount both look like this: the folder, or its
    ``Images``/``Transforms`` skeleton, exists with no data in it.
    """
    with os.scandir(root) as entries:
        return all(entry.is_dir() and not _has_entries(entry.path) for entry in entries)


class TestBase(unittest.TestCase, ABC):

    @staticmethod
    def use_cp() -> bool:
        return nornir_imageregistration.GetActiveComputationLib() == nornir_imageregistration.ComputationLib.cupy

    @property
    def classname(self) -> str:
        clsstr = str(self.__class__.__name__)
        return clsstr

    @property
    def TestInputPath(self) -> str:
        """Root of the external test corpus; skips the test when TESTINPUTPATH is unset or missing."""
        TestInputDir = os.environ.get("TESTINPUTPATH")
        if not TestInputDir:
            self.skipTest("needs_data: TESTINPUTPATH is not set (external test corpus, see TEST_DATA_SETUP.md)")
        if not os.path.isdir(TestInputDir):
            self.skipTest(f"needs_data: TESTINPUTPATH directory {TestInputDir} does not exist")
        if _corpus_is_empty(TestInputDir):
            self.skipTest(f"needs_data: TESTINPUTPATH {TestInputDir} holds no test data")
        return TestInputDir

    def RequireInputData(self, path: str) -> str:
        """Return *path*, or skip the test when that corpus directory is missing or empty.

        Tests reading the external corpus failed with unrelated assertions ("False is not
        true") when it was absent; a skip names the missing input instead. Only the corpus
        folder is checked: a corpus that is present but lacks a file this test needs still
        fails, since that is a broken fixture rather than a missing corpus.
        """
        if not os.path.isdir(path) or not _has_entries(path):
            self.skipTest(f"needs_data: test input {path} is missing or empty (TESTINPUTPATH corpus)")
        return path

    @property
    def TestOutputPath(self) -> str:
        if 'TESTOUTPUTPATH' in os.environ:
            TestOutputDir = os.environ["TESTOUTPUTPATH"]
            return os.path.join(TestOutputDir, self.classname, self._testMethodName)
        else:
            raise EnvironmentError("TESTOUTPUTPATH environment variable should specify output data directory")

    @property
    def TestLogPath(self) -> str:
        # if 'TESTOUTPUTPATH' in os.environ:
        # TestOutputDir = os.environ["TESTOUTPUTPATH"]
        return os.path.join(self.TestOutputPath, "Logs")

    # else:
    # self.fail("TESTOUTPUTPATH environment variable should specfify input data directory")

    # return None

    @property
    def TestProfilerOutputPath(self) -> str:
        return os.path.join(self.TestOutputPath, self._testMethodName + '.profile')

    def setUp(self):
        super(TestBase, self).setUp()
        self.VolumeDir = self.TestOutputPath

        # Remove output of earlier tests

        try:
            if os.path.exists(self.VolumeDir):
                shutil.rmtree(self.VolumeDir)
        except:
            pass

        try:
            os.makedirs(self.VolumeDir, exist_ok=True)
        except PermissionError as e:
            print(str(e))
            pass

        self.profiler = None

        if 'PROFILE' in os.environ:
            os.environ[
                'PROFILE'] = self.TestOutputPath  # Overwrite the value with the directory we want the profile data saved in
            self.profiler = cProfile.Profile()
            self.profiler.enable()

        SetupLogging(Level=logging.INFO)
        self.Logger = logging.getLogger(self.classname)

    def tearDown(self):

        # Bound the wait so a leaked pool becomes a failure of *this* test rather than
        # hanging the whole suite. Production ClosePools still waits forever by default;
        # that is intentional for pipelines, but catastrophic under pytest where one
        # stuck worker (and the MQTT / logging threads it holds open) stops every later
        # test. See .cursor/chunk0/CHUNK0-STATUS.md.
        try:
            nornir_pools.ClosePools(timeout=120)
        except TimeoutError as exc:
            self.fail(f"ClosePools timed out during tearDown: {exc}")

        if not self.profiler is None:
            self.profiler.dump_stats(self.TestProfilerOutputPath)

        super(TestBase, self).tearDown()


class ImageTestBase(TestBase):

    @property
    def ImportedDataPath(self) -> str:
        """``TESTINPUTPATH/Images``; skips the test when that corpus folder is missing or empty."""
        return self.RequireInputData(os.path.join(self.TestInputPath, "Images"))

    def GetImagePath(self, ImageFilename) -> str:
        return os.path.join(self.ImportedDataPath, ImageFilename)

    @property
    def TestOutputPath(self) -> str:
        return os.path.join(super(ImageTestBase, self).TestOutputPath, self.id().split('.')[-1])

    def setUp(self):
        super(ImageTestBase, self).setUp()


class TransformTestBase(TestBase):

    @property
    @abstractmethod
    def TestName(self) -> str:
        raise NotImplementedError("Test should override TestName property")

    @property
    def TestInputDataPath(self) -> str:
        """``TESTINPUTPATH/Transforms/<TestName>``; skips the test when missing or empty."""
        return self.RequireInputData(os.path.join(self.TestInputPath, 'Transforms', self.TestName))

    @property
    def ImportedDataPath(self) -> str:
        """``TESTINPUTPATH/Transforms/mosaics``; skips the test when missing or empty."""
        return self.RequireInputData(os.path.join(self.TestInputPath, "Transforms", "mosaics"))

    @property
    def TestOutputPath(self) -> str:
        return os.path.join(super(TransformTestBase, self).TestOutputPath, self.id().split('.')[-1])

    def GetMosaicFiles(self) -> list[AnyStr]:
        return glob.glob(os.path.join(self.ImportedDataPath, self.TestName, "*.mosaic"))

    def GetMosaicFile(self, filenamebase: str):
        (base, ext) = os.path.splitext(filenamebase)
        if ext is None or len(ext) == 0:
            filenamebase += '.mosaic'

        return glob.glob(os.path.join(self.TestInputDataPath, filenamebase + ".mosaic"))[0]

    def GetStosFiles(self, *args) -> list[AnyStr]:
        return glob.glob(os.path.join(self.TestInputDataPath, *args, "*.stos"))

    def GetStosFilePath(self, *args) -> str:
        '''Return a .stos file at a specific path'''
        filenamebase = args[-1]
        (base, ext) = os.path.splitext(filenamebase)
        if ext is None or len(ext) == 0:
            filenamebase += '.stos'

        path = os.path.join(self.TestInputDataPath, *args[0:-1], filenamebase)
        self.assertTrue(os.path.exists(path), f'{path} is missing')

        return path

    def GetTileFullPath(self, downsamplePath=None) -> str:
        if downsamplePath is None:
            downsamplePath = "001"

        return os.path.join(self.ImportedDataPath, self.TestName, "Leveled", "TilePyramid", downsamplePath)

    def setUp(self):
        if not os.path.exists(self.TestOutputPath):
            if six.PY3:
                os.makedirs(self.TestOutputPath, exist_ok=True)
            else:
                if not os.path.exists(self.TestOutputPath):
                    os.makedirs(self.TestOutputPath)

        super(TransformTestBase, self).setUp()


def array_distance(array: NDArray[np.floating]) -> NDArray[np.floating]:
    '''Convert an Mx2 array into a Mx1 array of euclidean distances'''
    if array.ndim == 1:
        return np.sqrt(np.sum(array ** 2))

    return np.sqrt(np.sum(array ** 2, 1))


if __name__ == "__main__":
    # import syssys.argv = ['', 'Test.testName']
    unittest.main()
