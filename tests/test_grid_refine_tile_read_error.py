"""Grid refine reports a tile read error as it happened, not as "Tile does not exist"."""

from __future__ import annotations

import errno

from nornir_imageregistration import local_distortion_correction


class _UnreadableTile:
    """Stands in for a Tile whose image file exists but cannot be read."""

    ImagePath = '/data/vW/TEM/0697/TEM/Leveled/TilePyramid/016/000.png'

    @property
    def Image(self):
        raise OSError(errno.ENOMEM, 'Cannot allocate memory')


def test_read_error_message_keeps_the_os_error() -> None:
    result = local_distortion_correction._warp_overlap_for_grid_refine(
        _UnreadableTile(), None, None, 1.0, True)  # type: ignore[arg-type]
    assert result.errormsg is not None
    assert 'Cannot allocate memory' in result.errormsg
    assert _UnreadableTile.ImagePath in result.errormsg
    assert 'does not exist' not in result.errormsg
