"""Translate keeps a tile whose every pair fails, placing it by its stage offsets.

RC3-v2 section 1506 (r02, 2026-12-04): masked NCC dropped every pair of 13 tiles (blurred or
far-off-stage tiles whose band-passed NCC stayed at 0.0-0.2 against a 0.22 cut). Layouts are
built from offsets alone, so those tiles were in no layout, and ``ToMosaicTileset`` left them out:
the Translated mosaic had 868 of the 881 input tiles, with nothing in the log. The code already
meant to place such a tile by its stage offsets, as it does any block no measured offset reaches.

The tiles here are cut from one smooth texture on a 3x3 grid; tile 8 (bottom right) is replaced
by an unrelated texture, so both of its pairs fall far below half the section's median NCC.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

import nornir_imageregistration
import nornir_imageregistration.transforms.factory as tfactory
import numpy as np
import scipy.ndimage
from nornir_imageregistration import arrange_mosaic
from nornir_imageregistration.translate_report import TranslateReport
from PIL import Image

_TILE = 128
_STEP = 96  # 32 px (25%) overlap between neighbours
_GRID = 3
_UNMATCHED = 8


def _true_position(tile_id: int) -> np.ndarray:
    row, col = divmod(tile_id, _GRID)
    return np.array([row * _STEP, col * _STEP], dtype=np.float64)


def _texture(size: int, seed: int) -> np.ndarray:
    texture = scipy.ndimage.gaussian_filter(np.random.default_rng(seed).random((size, size)), 2.0)
    return (texture - texture.min()) / (texture.max() - texture.min())


class TestUnmatchedTileIsKept(unittest.TestCase):

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix='test_unmatched_tile_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        size = _STEP * (_GRID - 1) + _TILE
        section, unrelated = _texture(size, 7), _texture(size, 31)
        self.paths: list[str] = []
        for tile_id in range(_GRID * _GRID):
            y, x = _true_position(tile_id).astype(int)
            source = unrelated if tile_id == _UNMATCHED else section
            path = os.path.join(self.tmpdir, f'Tile{tile_id:05d}.png')
            Image.fromarray((source[y:y + _TILE, x:x + _TILE] * 255).astype(np.uint8)).save(path)
            self.paths.append(path)

    def _tileset(self, positions: list[np.ndarray]):
        shape = np.array((_TILE, _TILE))
        transforms = [tfactory.CreateRigidTransform(target_image_shape=shape, source_image_shape=shape, rangle=0,
                                                    warped_offset=np.asarray(p, dtype=np.float64))
                      for p in positions]
        return nornir_imageregistration.mosaic_tileset.Create(transforms=transforms, imagepaths=self.paths,
                                                              image_to_source_space_scale=1.0)

    @staticmethod
    def _settings():
        return nornir_imageregistration.settings.TranslateSettings(
            min_overlap=0.05, max_relax_iterations=50, max_translate_iterations=2,
            feature_score_threshold=None, use_feature_score=False)

    def test_a_tile_whose_pairs_all_fail_stays_in_the_mosaic_at_its_stage_offset(self) -> None:
        report = TranslateReport()
        translated = self._tileset([_true_position(i) for i in range(_GRID * _GRID)]) \
            .ArrangeTilesWithTranslate(self._settings(), report=report)

        failed = {(p.A, p.B) for p in report.failed_pairs}
        self.assertEqual({(5, _UNMATCHED), (7, _UNMATCHED)}, failed)
        self.assertEqual(sorted(range(_GRID * _GRID)), sorted(translated.keys()))

        origin = np.asarray(translated[0].FixedBoundingBox.BottomLeft)
        for tile_id in range(_GRID * _GRID):
            position = np.asarray(translated[tile_id].FixedBoundingBox.BottomLeft) - origin
            np.testing.assert_allclose(position, _true_position(tile_id), atol=2.0, err_msg=f'tile {tile_id}')

        # The report still lists it as a group of its own.
        self.assertIn([_UNMATCHED], report.groups)

        # The graph sidecar lists it as a component with no edges of its own, joined to the rest
        # only by stage-merge rows.
        component = report.groups.index([_UNMATCHED])
        rows = [e for e in report.graph if _UNMATCHED in (e.A, e.B)]
        self.assertTrue(rows)
        for edge in rows:
            self.assertEqual('stage-merge', edge.source)
            self.assertIn(component, (edge.component_A, edge.component_B))
            self.assertNotEqual(edge.component_A, edge.component_B)

    def test_a_tile_that_overlaps_nothing_stays_in_the_mosaic(self) -> None:
        positions = [_true_position(i) for i in range(_GRID * _GRID)]
        positions[_UNMATCHED] = positions[_UNMATCHED] + np.array((4000.0, 0.0))
        layout, _ = arrange_mosaic.TranslateTiles2(self._tileset(positions), self._settings())
        self.assertIn(_UNMATCHED, layout.nodes)
        offset = np.asarray(layout.nodes[_UNMATCHED].Position) - np.asarray(layout.nodes[0].Position)
        np.testing.assert_allclose(offset, positions[_UNMATCHED] - positions[0], atol=2.0)


if __name__ == '__main__':
    unittest.main()
