"""Translate keeps a pair whose NCC is low but whose peak is clean (MATCH_CLEAN_PEAK_RATIO).

Dominic's Canto-Soler organoid capture (SerialEM, OneView 4096 px tiles, 2026-12-10): low-texture,
noisy tissue, section median masked NCC 0.218, and stage backlash that shifts rows 150-300 full-res px
against each other. The true row-to-row overlaps had a clean peak but an NCC below half the section
median, so ``_FindTileOffsets`` dropped them and translate left every row at its stage offset.

The end-to-end test cuts a 2 x 4 grid of ds4-sized tiles from a noisy texture. The second row was imaged
later and sees the tissue partly changed (lower NCC to the first row), and its stage positions are wrong
by ``_SLIP`` px. The in-row pairs set the section median; the cross-row pairs score below half of it but
keep a clean peak (ratio ~2). The stubbed test checks that a below-cut pair with a flat peak (a no-match
pair) or no peak ratio still fails.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

import nornir_imageregistration
import nornir_imageregistration.transforms.factory as tfactory
import numpy as np
import scipy.ndimage
from nornir_imageregistration import arrange_mosaic
from nornir_imageregistration.translate_report import TranslateReport
from PIL import Image

_TILE = 1024
_OVERLAP = 153  # 15%, as 614 of 4096 px on the Dominic capture (ds4: 1024 px tiles)
_STEP = _TILE - _OVERLAP
_ROWS, _COLS = 2, 4
_SLIP = 40  # the second row's true position below its stage position (ds4 px; 160 full-res px)
_NOISE = 5.0  # pixel noise relative to the tissue's standard deviation


def _settings() -> nornir_imageregistration.settings.TranslateSettings:
    """The pipeline's translate settings (Pipelines.xml defaults), with fewer relaxation iterations."""
    return nornir_imageregistration.settings.TranslateSettings(
        min_overlap=0.05, excess_scalar=1.0, max_translate_iterations=5, max_relax_iterations=200,
        max_relax_tension_cutoff=0.5, feature_score_threshold=None, use_feature_score=False)


def _true_position(tile_id: int) -> np.ndarray:
    row, col = divmod(tile_id, _COLS)
    return np.array([row * _STEP + (_SLIP if row > 0 else 0), col * _STEP], dtype=np.float64)


def _stage_position(tile_id: int) -> np.ndarray:
    row, col = divmod(tile_id, _COLS)
    return np.array([row * _STEP, col * _STEP], dtype=np.float64)


class _NoisyGrid(unittest.TestCase):
    """Tiles of a 2 x 4 grid; tile ID = row * 4 + column. The second row sees the tissue with correlation *rho*."""

    rho: float = 0.5

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix='test_clean_peak_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        rng = np.random.default_rng(5)
        shape = (_STEP * (_ROWS - 1) + _TILE + _SLIP, _STEP * (_COLS - 1) + _TILE)

        def tissue() -> np.ndarray:
            field = scipy.ndimage.gaussian_filter(rng.standard_normal(shape), 2.0)
            return field / field.std()

        first, other = tissue(), tissue()
        later = self.rho * first + np.sqrt(1.0 - self.rho ** 2) * other
        self.paths = []
        for tile_id in range(_ROWS * _COLS):
            y, x = _true_position(tile_id).astype(int)
            field = first if tile_id < _COLS else later
            tile = field[y:y + _TILE, x:x + _TILE] + _NOISE * rng.standard_normal((_TILE, _TILE))
            tile = (tile - tile.min()) / (tile.max() - tile.min())
            path = os.path.join(self.tmpdir, f'Tile{tile_id:05d}.png')
            Image.fromarray(np.rint(tile * 255).astype(np.uint8)).save(path)
            self.paths.append(path)

    def translate(self) -> tuple[nornir_imageregistration.layout.Layout, TranslateReport]:
        shape = np.array((_TILE, _TILE))
        transforms = [tfactory.CreateRigidTransform(target_image_shape=shape, source_image_shape=shape, rangle=0,
                                                    warped_offset=_stage_position(i))
                      for i in range(_ROWS * _COLS)]
        tileset = nornir_imageregistration.mosaic_tileset.Create(transforms=transforms, imagepaths=self.paths,
                                                                 image_to_source_space_scale=1.0)
        report = TranslateReport()
        layout, _ = arrange_mosaic.TranslateTiles2(tileset, _settings(), report=report)
        return layout, report

    @staticmethod
    def row_error(layout: nornir_imageregistration.layout.Layout) -> float:
        """Largest disagreement with the true layout once both are pinned at tile 0."""
        error = 0.0
        for tile_id, node in layout.nodes.items():
            expected = _true_position(tile_id) - _true_position(0)
            measured = np.asarray(node.Position) - np.asarray(layout.nodes[0].Position)
            error = max(error, float(np.max(np.abs(measured - expected))))
        return error


class TestCleanPeakBelowTheNccCut(_NoisyGrid):
    rho = 0.35

    def test_the_slipped_row_is_placed_by_its_clean_low_ncc_pairs(self) -> None:
        layout, report = self.translate()
        self.assertEqual([], report.failed_pairs)
        self.assertEqual([_ROWS * _COLS], [len(g) for g in report.groups])
        self.assertLess(self.row_error(layout), 3.0)

        # The premise: every cross-row pair is below the NCC cut, so only the peak-ratio test keeps it.
        ncc = {(e.A, e.B): e.ncc for e in report.graph if e.source == 'measured'}
        cross = [v for (a, b), v in ncc.items() if a // _COLS != b // _COLS]
        self.assertEqual(_COLS, len(cross))
        self.assertLess(max(cross), arrange_mosaic.MATCH_NCC_RATIO * float(np.median(list(ncc.values()))))


def _overlap(a_id: int, b_id: int) -> SimpleNamespace:
    rect = nornir_imageregistration.Rectangle.CreateFromBounds((0, 0, 8, 8))

    def tile(i: int) -> SimpleNamespace:
        return SimpleNamespace(ID=i, ImagePath=f'{i}.png',
                               FixedBoundingBox=SimpleNamespace(Center=np.array((0.0, 10.0 * i))))

    return SimpleNamespace(ID=(a_id, b_id), A=tile(a_id), B=tile(b_id),
                           scaled_overlapping_source_rect_A=rect, scaled_overlapping_source_rect_B=rect,
                           scaled_offset=np.array((0.0, 10.0)), normalized_feature_scores=None)


class TestPeakRatioDecidesBelowTheCut(unittest.TestCase):
    """_FindTileOffsets with measured records stubbed: (NCC, peak ratio) per pair."""

    def _run(self, measured: dict[tuple[int, int], tuple[float, float | None]]):
        def fake(path_a: str, path_b: str, *args, **kwargs) -> nornir_imageregistration.AlignmentRecord:
            ncc, peak_ratio = measured[(int(path_a.split('.')[0]), int(path_b.split('.')[0]))]
            record = nornir_imageregistration.AlignmentRecord(peak=(0.0, 10.0), weight=50.0, peak_ratio=peak_ratio)
            record.masked_ncc = ncc  # type: ignore[attr-defined]
            return record

        failed: dict[tuple[int, int], str] = {}
        with mock.patch.object(arrange_mosaic, '__tile_offset_remote', side_effect=fake), \
                mock.patch.object(arrange_mosaic.nornir_pools, 'GetGlobalMultithreadingPool',
                                  arrange_mosaic.nornir_pools.GetGlobalSerialPool):
            overlaps: Any = [_overlap(a, b) for a, b in measured]  # stand-ins for TileOverlap
            layout = arrange_mosaic._FindTileOffsets(overlaps, excess_scalar=1.0,
                                                    image_to_source_space_scale=1.0, failed_pairs=failed)
        return layout, failed

    def test_a_clean_peak_below_the_cut_is_kept_and_a_flat_one_is_not(self) -> None:
        # Median 0.22 -> cut 0.11. 5-6 is a clean low-NCC match; 6-7 a no-match pair (RC1 0004: 1.01-1.37).
        measured = {(1, 2): (0.22, 2.6), (2, 3): (0.23, 2.4), (3, 4): (0.21, 2.8), (4, 5): (0.22, 1.1),
                    (5, 6): (0.09, 2.1), (6, 7): (0.09, 1.37), (7, 8): (0.05, None)}
        layout, failed = self._run(measured)
        for a, b in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]:
            self.assertTrue(layout.nodes[a].ContainsOffset(b), (a, b))
            self.assertNotIn((a, b), failed)
        for pair in [(6, 7), (7, 8)]:
            self.assertFalse(layout.nodes[pair[0]].ContainsOffset(pair[1]), pair)
            self.assertIn('peak ratio', failed[pair])


if __name__ == '__main__':
    unittest.main()
