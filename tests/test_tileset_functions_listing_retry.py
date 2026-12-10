"""Directory listings in tileset_functions retry the transient errors a busy CIFS share gives."""
import errno
import os
import tempfile
import unittest
from unittest import mock

from nornir_imageregistration import io_retry, tileset_functions


class _FlakyScandir:
    """os.scandir that raises EAGAIN the first ``failures`` times, then lists for real."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0
        self._real = os.scandir

    def __call__(self, path):
        self.calls += 1
        if self.calls <= self.failures:
            raise BlockingIOError(errno.EAGAIN, 'Resource temporarily unavailable', path)
        return self._real(path)


class TestListingRetry(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.dir = self._dir.name
        for name in ('X000_Y000.png', 'X001_Y002.png', 'notes.txt'):
            open(os.path.join(self.dir, name), 'w').close()

    def tearDown(self) -> None:
        self._dir.cleanup()

    def test_grid_coords_survive_eagain(self) -> None:
        flaky = _FlakyScandir(2)
        with mock.patch.object(tileset_functions.os, 'scandir', flaky), \
                mock.patch.object(io_retry.time, 'sleep'):
            coords = tileset_functions.list_grid_tile_coords(self.dir, '', '.png')
        self.assertEqual({(0, 0), (1, 2)}, coords)
        self.assertEqual(3, flaky.calls)

    def test_names_survive_eagain(self) -> None:
        flaky = _FlakyScandir(1)
        with mock.patch.object(tileset_functions.os, 'scandir', flaky), \
                mock.patch.object(io_retry.time, 'sleep'):
            names = tileset_functions.list_directory_names(self.dir)
        self.assertEqual(3, len(names))

    def test_missing_directory_is_empty(self) -> None:
        missing = os.path.join(self.dir, 'nope')
        self.assertEqual(set(), tileset_functions.list_grid_tile_coords(missing, '', '.png'))
        self.assertEqual([], tileset_functions.list_directory_names(missing))


if __name__ == '__main__':
    unittest.main()
