"""Regression for #187: warn when existing pyramid sources fail to load."""
from __future__ import annotations

import builtins
import errno
import functools
import logging
import os
import tempfile
import unittest
from unittest import mock

import numpy
from PIL import Image

import nornir_shared.files
from nornir_imageregistration import tileset_functions


def _write_tile(path: str, width: int = 64, height: int = 64) -> None:
    Image.new('L', (width, height), 128).save(path)


class TestPyramidIncompleteLoadWarning(unittest.TestCase):
    def test_an_existing_quadrant_that_fails_to_decode_fails_the_tile(self) -> None:
        """#187, then RC1_Crush (2026-12-11): a present source that does not load is not empty space. A warning and a
        tile with a black quarter (or no tile, leaving the old one) let the level be marked built over old pixels;
        the tile now fails, naming the source."""
        with tempfile.TemporaryDirectory() as temp_dir:
            top_left = os.path.join(temp_dir, 'tl.png')
            top_right = os.path.join(temp_dir, 'tr.png')
            bottom_left = os.path.join(temp_dir, 'bl.png')
            bottom_right = os.path.join(temp_dir, 'br.png')
            for path in (top_left, top_right, bottom_left):
                _write_tile(path)
            with open(bottom_right, 'wb') as handle:
                handle.write(b'not-a-png')
            output_path = os.path.join(temp_dir, 'tile.png')

            with self.assertRaises(OSError) as raised:
                tileset_functions.CreateOneTilesetTileWithPillow(
                    (64, 64),
                    TopLeft=top_left,
                    TopRight=top_right,
                    BottomLeft=bottom_left,
                    BottomRight=bottom_right,
                    OutputFileFullPath=output_path,
                )

            self.assertFalse(os.path.exists(output_path))
            self.assertIn('br.png', str(raised.exception))
            self.assertIn('unreadable', str(raised.exception))

    def test_missing_quadrant_still_silent(self) -> None:
        """Absent edge tiles remain an expected case without a failure warning."""
        with tempfile.TemporaryDirectory() as temp_dir:
            top_left = os.path.join(temp_dir, 'tl.png')
            _write_tile(top_left)
            output_path = os.path.join(temp_dir, 'tile.png')

            with self.assertNoLogs(
                    'nornir_imageregistration.tileset_functions', level='WARNING'):
                tileset_functions.CreateOneTilesetTileWithPillow(
                    (64, 64),
                    TopLeft=top_left,
                    TopRight=os.path.join(temp_dir, 'tr.png'),
                    BottomLeft=os.path.join(temp_dir, 'bl.png'),
                    BottomRight=os.path.join(temp_dir, 'br.png'),
                    OutputFileFullPath=output_path,
                )

            self.assertTrue(os.path.isfile(output_path))


class TestPyramidSourceOnABusyShare(unittest.TestCase):
    """RC1_Crush 322 on build2: the SMB server ran out of open handles (EMFILE through the CIFS client) while a
    pyramid level read its sources from the share. A refused quadrant is not empty space."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = temp.name
        self.quadrants = {}
        for name, value in (('tl', 40), ('tr', 80), ('bl', 120), ('br', 200)):
            path = os.path.join(self.dir, f'{name}.png')
            Image.new('L', (64, 64), value).save(path)
            self.quadrants[name] = path
        # Two attempts, no waits: the retry schedule itself is nornir_shared's and tested there.
        fast_retry = functools.partial(nornir_shared.files.retry_transient_read, attempts=2, base_delay_s=0)
        patcher = mock.patch.object(nornir_shared.files, 'retry_transient_read', fast_retry)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _build(self, output_name: str, refusals: int) -> str:
        """Build the tile while opening br.png for reading fails with EMFILE *refusals* times."""
        output_path = os.path.join(self.dir, output_name)
        real_open = builtins.open
        left = [refusals]

        def busy_open(file, mode='r', *args, **kwargs):
            if isinstance(file, str) and file.endswith('br.png') and 'r' in mode and left[0] > 0:
                left[0] -= 1
                raise OSError(errno.EMFILE, 'Too many open files', file)
            return real_open(file, mode, *args, **kwargs)

        with mock.patch('builtins.open', busy_open):
            tileset_functions.CreateOneTilesetTileWithPillow(
                (64, 64), TopLeft=self.quadrants['tl'], TopRight=self.quadrants['tr'],
                BottomLeft=self.quadrants['bl'], BottomRight=self.quadrants['br'], OutputFileFullPath=output_path)
        return output_path

    def test_a_refused_quadrant_is_read_again(self) -> None:
        expected = self._build('expected.png', refusals=0)
        retried = self._build('retried.png', refusals=1)
        with Image.open(expected) as want, Image.open(retried) as got:
            numpy.testing.assert_array_equal(numpy.asarray(got), numpy.asarray(want))

    def test_a_quadrant_the_share_keeps_refusing_fails_the_tile(self) -> None:
        with self.assertRaises(OSError) as raised:
            self._build('refused.png', refusals=10)
        self.assertEqual(raised.exception.errno, errno.EMFILE)
        self.assertFalse(os.path.exists(os.path.join(self.dir, 'refused.png')))


if __name__ == '__main__':
    unittest.main()
