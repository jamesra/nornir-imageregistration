"""MergeDisconnectedLayoutsWithOffsets puts the absorbed layout where the tile offsets say.

The merge measured ``error = (B_Pos - A_Pos) - offset`` with A and B the offset key's tiles, then
translated the absorbed layout (the higher list index) by ``+error``. That cures the error only when
the absorbed layout holds the key's A tile; when it holds the B tile it doubles the error. Translate
merges its disconnected blocks this way on every pass from the positions the last pass left, so a
block's stage error grew 2x per pass: RC3-v2 section 1506 (r02 inputs) ended with blocks thousands
of pixels from their stage offsets.
"""

from __future__ import annotations

import numpy as np
import pytest

import nornir_imageregistration
from nornir_imageregistration.layout import Layout, MergeDisconnectedLayoutsWithOffsets


@pytest.fixture(autouse=True)
def _host_backend():
    nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)


def _single(node_id: int, position: tuple[float, float]) -> Layout:
    layout = Layout()
    layout.CreateNode(node_id, np.asarray(position, dtype=np.float64))
    return layout


@pytest.mark.parametrize('order', [(1, 2), (2, 1)])
def test_two_tiles_end_at_their_offset_whichever_layout_comes_first(order):
    layouts = {1: _single(1, (0.0, 0.0)), 2: _single(2, (100.0, 0.0))}
    merged = MergeDisconnectedLayoutsWithOffsets([layouts[i] for i in order], {(1, 2): np.array((10.0, 0.0))})
    np.testing.assert_allclose(merged.GetPosition(2) - merged.GetPosition(1), (10.0, 0.0))


@pytest.mark.parametrize('order', [(0, 1, 2), (2, 1, 0), (1, 0, 2), (2, 0, 1)])
def test_three_blocks_end_at_their_stage_offsets(order):
    """Two-tile blocks whose cross offsets are consistent are joined exactly, in any list order."""
    def block(ids: tuple[int, int], origin: tuple[float, float]) -> Layout:
        layout = Layout()
        layout.CreateNode(ids[0], np.asarray(origin, dtype=np.float64))
        layout.CreateNode(ids[1], np.asarray(origin, dtype=np.float64) + (0.0, 10.0))
        layout.SetOffset(ids[0], ids[1], np.array((0.0, 10.0)), 1.0)
        return layout

    blocks = [block((1, 2), (0.0, 0.0)), block((3, 4), (500.0, -300.0)), block((5, 6), (-70.0, 900.0))]
    offsets = {(2, 3): np.array((0.0, 10.0)), (4, 5): np.array((0.0, 10.0)), (1, 3): np.array((0.0, 20.0))}
    merged = MergeDisconnectedLayoutsWithOffsets([blocks[i] for i in order], offsets)
    for tile_id in range(1, 7):
        np.testing.assert_allclose(merged.GetPosition(tile_id) - merged.GetPosition(1), (0.0, 10.0 * (tile_id - 1)),
                                   err_msg=f'tile {tile_id}')
