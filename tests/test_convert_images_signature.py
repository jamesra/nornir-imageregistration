"""ConvertImagesInDict keeps its parameter names and order (callers pass keywords)."""

from __future__ import annotations

import inspect
import unittest

import nornir_imageregistration as nir


class TestConvertImagesInDictSignature(unittest.TestCase):

    def test_parameters_are_the_ones_the_body_reads_in_order(self) -> None:
        names = list(inspect.signature(nir.ConvertImagesInDict).parameters)
        self.assertEqual(names, ['ImagesToConvertDict', 'Flip', 'Flop', 'InputBpp', 'OutputBpp', 'Invert',
                                 'bDeleteOriginal', 'MinMax', 'Gamma', 'progress_name', 'progress_task_key',
                                 'SourceGains'])


if __name__ == '__main__':
    unittest.main()
