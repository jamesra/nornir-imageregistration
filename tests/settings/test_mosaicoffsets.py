import os
import importlib.util
import sys
import unittest
from unittest import mock
from pathlib import Path

import nornir_imageregistration


def _load_setup_imagetest_module():
    module_name = "nornir_imageregistration_tests_setup_imagetest"
    existing = sys.modules.get(module_name, None)
    if existing is not None:
        return existing

    module_path = Path(__file__).resolve().parents[1] / "setup_imagetest.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


TestBase = _load_setup_imagetest_module().TestBase


class TestMosaicOffsetSettings(TestBase):

    def testSaveLoadMosaicOffsets(self):
        offsets = [nornir_imageregistration.settings.TileOffset(1, 2, 342.0, -23.9, None),
                   nornir_imageregistration.settings.TileOffset(43, 44, -231.2, 34.1, "#Science should be funded"),
                   nornir_imageregistration.settings.TileOffset(1, 0, -131.2, 54.2, "Yes"),
                   nornir_imageregistration.settings.TileOffset(1, 3, -1, 355.2),
                   nornir_imageregistration.settings.TileOffset(998, 1001, -3848.4, 4352.000, "Yes")]

        offsets_path = os.path.join(self.TestOutputPath, "mosaic_offsets.json")
        self.assertFalse(os.path.exists(offsets_path), f"{offsets_path} file should not exist at start of test")

        nornir_imageregistration.settings.SaveMosaicOffsets(offsets, offsets_path)
        self.assertTrue(os.path.exists(offsets_path), f"{offsets_path} File should exist after saving")

        offsets_reload = nornir_imageregistration.settings.LoadMosaicOffsets(offsets_path)
        self.assertTrue(len(offsets_reload) == len(offsets), "Settings loaded from disk should match value saved")

        sorted_offsets = sorted(offsets, key=lambda k: k.ID)

        for (i, _) in enumerate(sorted_offsets):
            self.assertTrue(sorted_offsets[i] == offsets_reload[i],
                            f'Item {i} does not match:\n\t{sorted_offsets[i]}\n\t{offsets_reload[i]}')

    def _tile_offsets(self, comment):
        return [nornir_imageregistration.settings.TileOffset(1, 2, 342.0, -23.9, comment)]

    def testNonAsciiCommentIsSavedAsUtf8AndRoundTrips(self):
        """The Comment column is free text: it is written as UTF-8 whatever the locale code page is."""
        comment = "M\u00fcller \u03bcm \u9855"
        path = os.path.join(self.TestOutputPath, "mosaic_offsets_utf8.txt")
        nornir_imageregistration.settings.SaveMosaicOffsets(self._tile_offsets(comment), path)

        with open(path, 'rb') as f:
            self.assertIn(comment, f.read().decode('utf-8'))
        self.assertEqual(nornir_imageregistration.settings.LoadMosaicOffsets(path)[0].Comment, comment)
        self.assertEqual(os.listdir(os.path.dirname(path)).count(os.path.basename(path) + '.tmp'), 0)

    def testLegacyLocaleEncodedFileStillLoads(self):
        """Files written before the UTF-8 change used the Windows code page; they still load."""
        path = os.path.join(self.TestOutputPath, "mosaic_offsets_cp1252.txt")
        with open(path, 'wb') as f:
            f.write("A    B    Y        X        Comment\n   1    2    342.0    -23.9 M\u00fcller\n".encode('cp1252'))
        self.assertEqual(nornir_imageregistration.settings.LoadMosaicOffsets(path)[0].Comment, "M\u00fcller")

    def testFailedSaveKeepsPreviousFileAndLeavesNoTempFile(self):
        """A save that fails part way (unencodable text) keeps the old file and removes its temp file."""
        path = os.path.join(self.TestOutputPath, "mosaic_offsets_failed.txt")
        nornir_imageregistration.settings.SaveMosaicOffsets(self._tile_offsets("old"), path)
        with open(path, 'rb') as f:
            before = f.read()

        with self.assertRaises(UnicodeEncodeError):
            nornir_imageregistration.settings.SaveMosaicOffsets(self._tile_offsets("bad \ud800"), path)

        with open(path, 'rb') as f:
            self.assertEqual(f.read(), before)
        self.assertFalse(os.path.exists(path + '.tmp'))


    def testReplaceRefusedWritesInPlaceAndLeavesNoTempFile(self):
        """Windows refuses os.replace while another process holds the file open; the text is then written in place."""
        path = os.path.join(self.TestOutputPath, "mosaic_offsets_locked.txt")
        nornir_imageregistration.settings.SaveMosaicOffsets(self._tile_offsets("old"), path)

        with mock.patch('os.replace', side_effect=PermissionError(5, 'Access is denied')):
            nornir_imageregistration.settings.SaveMosaicOffsets(self._tile_offsets("M\u00fcller new"), path)

        self.assertEqual(nornir_imageregistration.settings.LoadMosaicOffsets(path)[0].Comment, "M\u00fcller new")
        self.assertFalse(os.path.exists(path + '.tmp'))


    def testEveryOpenInSaveNamesUtf8(self):
        """Temp write and in-place fallback both name UTF-8, whatever the locale (PYTHONUTF8 or not)."""
        import builtins
        path = os.path.join(self.TestOutputPath, "mosaic_offsets_open_spy.txt")
        real_open = builtins.open
        encodings = []

        def spy(file, mode='r', *args, **kwargs):
            if 'w' in mode:
                encodings.append(kwargs.get('encoding'))
            return real_open(file, mode, *args, **kwargs)

        with mock.patch('builtins.open', spy), \
                mock.patch('os.replace', side_effect=PermissionError(5, 'Access is denied')):
            nornir_imageregistration.settings.SaveMosaicOffsets(self._tile_offsets("x"), path)

        self.assertEqual(encodings, ['utf-8', 'utf-8'])


if __name__ == "__main__":
    # import sys;sys.argv = ['', 'Test.testSaveLoadTranslateSettings']
    unittest.main()
