"""Known (manual) offsets in translate, and the translate report's join check.

RC3 1637 (2026-10-31): a 300-tile block's stage positions were ~5,500 px off, every pair across
the join failed, and translate attached the block by its stage offset with no warning. The
manual-offsets CSV that could have fixed it was read into ``TranslateSettings.known_offsets``
but nothing in translate ever used it.

These tests cut tiles from one smooth texture, so overlapping tiles really match, then:

- displace one column of tiles far enough that its overlaps vanish, and check a single known
  offset reattaches it where its texture continues;
- score joins on correct and misplaced layouts, and check only the misplaced one is flagged;
- round-trip the offsets file and its content checksum;
- drop the measured spring of a pair a no-overlap row names (``nan nan``);
- check the sign convention end to end: an image_overlap answer (B's origin in A's image frame) used as
  a known offset puts the two tiles' FixedBoundingBoxes exactly that far apart.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from typing import ClassVar
from unittest import mock

import nornir_imageregistration
import nornir_imageregistration.transforms.factory as tfactory
import numpy as np
import scipy.ndimage
from nornir_imageregistration import arrange_mosaic, translate_report
from nornir_imageregistration.settings import (
    LoadMosaicOffsets,
    MosaicOffsetsChecksum,
    SaveMosaicOffsets,
    TileOffset,
)
from nornir_imageregistration.translate_report import (
    TranslateReport,
    load_known_offsets,
)
from PIL import Image

_TILE = 128
_STEP = 96  # 32 px (25%) overlap between neighbours
_GRID = 3
_FAR = 4000.0  # displacement that leaves the moved column with no overlap at all


def _settings(known_offsets=None):
    return nornir_imageregistration.settings.TranslateSettings(
        min_overlap=0.05, max_relax_iterations=50, max_translate_iterations=2,
        feature_score_threshold=None, use_feature_score=False, known_offsets=known_offsets)


def _true_position(tile_id: int) -> np.ndarray:
    row, col = divmod(tile_id, _GRID)
    return np.array([row * _STEP, col * _STEP], dtype=np.float64)


class _TextureTiles(unittest.TestCase):
    """A 3x3 grid of tiles cut from one texture; tile ID = row * 3 + column."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='test_known_offsets_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        size = _STEP * (_GRID - 1) + _TILE
        texture = scipy.ndimage.gaussian_filter(np.random.default_rng(7).random((size, size)), 2.0)
        texture = (texture - texture.min()) / (texture.max() - texture.min())
        self.paths = []
        for tile_id in range(_GRID * _GRID):
            y, x = _true_position(tile_id).astype(int)
            path = os.path.join(self.tmpdir, f'Tile{tile_id:05d}.png')
            Image.fromarray((texture[y:y + _TILE, x:x + _TILE] * 255).astype(np.uint8)).save(path)
            self.paths.append(path)

    def tileset(self, positions):
        shape = np.array((_TILE, _TILE))
        transforms = [tfactory.CreateRigidTransform(target_image_shape=shape, source_image_shape=shape, rangle=0,
                                                    warped_offset=np.asarray(p, dtype=np.float64))
                      for p in positions]
        return nornir_imageregistration.mosaic_tileset.Create(transforms=transforms, imagepaths=self.paths,
                                                              image_to_source_space_scale=1.0)

    @staticmethod
    def right_column_moved(displacement):
        return [_true_position(i) + (displacement if i % _GRID == _GRID - 1 else 0) for i in range(_GRID * _GRID)]

    @staticmethod
    def relative_error(layout) -> float:
        """Largest disagreement with the true layout once both are pinned at tile 0."""
        error = 0.0
        for tile_id, node in layout.nodes.items():
            expected = _true_position(tile_id) - _true_position(0)
            measured = np.asarray(node.Position) - np.asarray(layout.nodes[0].Position)
            error = max(error, float(np.max(np.abs(measured - expected))))
        return error


class TestKnownOffsetsJoinGroups(_TextureTiles):

    def test_without_a_known_offset_the_moved_column_stays_at_its_stage_offset(self):
        report = TranslateReport()
        layout, _ = arrange_mosaic.TranslateTiles2(self.tileset(self.right_column_moved((_FAR, 0))), _settings(),
                                                   report=report)
        self.assertGreater(self.relative_error(layout), _FAR / 2)
        self.assertEqual([6, 3], [len(g) for g in report.groups])

    def test_one_known_offset_reattaches_the_column_where_its_texture_continues(self):
        # Tile 1 (row 0, column 1) to tile 2 (row 0, column 2): one step right.
        known = [TileOffset(A=1, B=2, Y=0.0, X=float(_STEP))]
        report = TranslateReport()
        layout, _ = arrange_mosaic.TranslateTiles2(self.tileset(self.right_column_moved((_FAR, 0))),
                                                   _settings(known), report=report)
        self.assertLess(self.relative_error(layout), 2.0)
        self.assertEqual([9], [len(g) for g in report.groups])
        self.assertEqual([{'A': 1, 'B': 2, 'Y': 0.0, 'X': float(_STEP), 'comment': None}], report.known_offsets)

    def test_a_known_offset_written_b_first_means_the_same_thing(self):
        known = [[2, 1, 0.0, -float(_STEP)]]  # a plain row, as settings JSON would carry it
        layout, _ = arrange_mosaic.TranslateTiles2(self.tileset(self.right_column_moved((_FAR, 0))),
                                                   _settings(known))
        self.assertLess(self.relative_error(layout), 2.0)

    def test_a_known_offset_naming_a_missing_tile_is_reported_and_skipped(self):
        report = TranslateReport()
        arrange_mosaic.TranslateTiles2(self.tileset([_true_position(i) for i in range(9)]),
                                       _settings([TileOffset(A=1, B=99, Y=0.0, X=0.0)]), report=report)
        self.assertEqual([], report.known_offsets)
        self.assertEqual(1, len(report.known_offsets_skipped))
        self.assertIn('99', report.known_offsets_skipped[0]['reason'])

    def test_known_offsets_leave_an_already_connected_layout_alone(self):
        positions = [_true_position(i) for i in range(9)]
        without, _ = arrange_mosaic.TranslateTiles2(self.tileset(positions), _settings())
        with_known, _ = arrange_mosaic.TranslateTiles2(self.tileset(positions),
                                                       _settings([TileOffset(A=1, B=2, Y=0.0, X=float(_STEP))]))
        self.assertLess(self.relative_error(without), 2.0)
        self.assertLess(self.relative_error(with_known), 2.0)


class TestNoOverlapRows(_TextureTiles):
    """A ManualOffsets row ``A B nan nan`` says the pair does not overlap: translate drops its spring."""
    RIGHT_SEAM: ClassVar[list[tuple[int, int]]] = [(1, 2), (4, 5), (7, 8)]

    def test_dropping_every_spring_across_a_seam_splits_the_groups(self):
        # Diagonal overlaps are excluded, so only these three pairs join the right column to the rest.
        known = [TileOffset.CreateNoOverlap(a, b) for a, b in self.RIGHT_SEAM]
        report = TranslateReport()
        layout, _ = arrange_mosaic.TranslateTiles2(self.tileset([_true_position(i) for i in range(9)]),
                                                   _settings(known), report=report)
        self.assertEqual([[0, 1, 3, 4, 6, 7], [2, 5, 8]], report.groups)
        self.assertEqual([], report.failed_pairs)
        self.assertEqual({'A': 1, 'B': 2, 'Y': None, 'X': None, 'no_overlap': True, 'comment': 'no overlap'},
                         report.known_offsets[0])
        self.assertEqual(3, len(report.known_offsets))
        # Nothing places the column against the rest any more, so it stays where it started.
        self.assertLess(self.relative_error(layout), 2.0)

    def test_one_dropped_spring_leaves_the_rest_holding(self):
        report = TranslateReport()
        layout, _ = arrange_mosaic.TranslateTiles2(self.tileset(self.right_column_moved((_TILE // 4, 0))),
                                                   _settings([TileOffset.CreateNoOverlap(4, 5)]), report=report)
        self.assertEqual([9], [len(g) for g in report.groups])
        self.assertLess(self.relative_error(layout), 2.0)

    def test_a_cut_survives_every_pass_although_the_pair_is_measured_again(self):
        # The moved column makes every pass re-measure 4|5 (its expected offset changes as the column
        # relaxes). The cut must still be missing from the final graph.
        measured: list[set[tuple[int, int]]] = []
        find_tile_offsets = arrange_mosaic._FindTileOffsets

        def spy(overlaps, *args, **kwargs):
            measured.append({tuple(int(i) for i in o.ID) for o in overlaps})
            return find_tile_offsets(overlaps, *args, **kwargs)

        report = TranslateReport()
        with mock.patch.object(arrange_mosaic, '_FindTileOffsets', side_effect=spy):
            layout, _ = arrange_mosaic.TranslateTiles2(self.tileset(self.right_column_moved((_TILE // 4, 0))),
                                                       _settings([TileOffset.CreateNoOverlap(4, 5)]), report=report)
        self.assertGreaterEqual(report.passes, 2)
        self.assertTrue(all((4, 5) in pairs for pairs in measured[:2]), measured)
        self.assertFalse(layout.ContainsOffset((4, 5)))
        self.assertNotIn((4, 5), {(e.A, e.B) for e in report.graph})

    def test_apply_removes_the_spring_and_leaves_weights_alone(self):
        layout = nornir_imageregistration.layout.Layout()
        for tile_id, position in ((1, (0.0, 0.0)), (2, (0.0, 96.0)), (3, (96.0, 0.0))):
            layout.CreateNode(tile_id, np.array(position))
        layout.SetOffset(1, 2, np.array([0.0, 96.0]), 0.5)
        layout.SetOffset(1, 3, np.array([96.0, 0.0]), 0.5)
        arrange_mosaic._apply_known_offsets(layout, [TileOffset.CreateNoOverlap(2, 1)],
                                            nornir_imageregistration.mosaic_tileset.MosaicTileset(1.0))
        self.assertFalse(layout.ContainsOffset((1, 2)))
        self.assertTrue(layout.ContainsOffset((1, 3)))
        self.assertEqual(0.5, layout.nodes[1].GetWeight(3))

    def test_a_no_overlap_row_contradicting_a_known_offset_is_skipped(self):
        known = [TileOffset(A=1, B=2, Y=0.0, X=float(_STEP)), TileOffset.CreateNoOverlap(1, 2)]
        usable, skipped = arrange_mosaic._known_offset_links(known, self.tileset([_true_position(i) for i in range(9)]))
        self.assertEqual([known[0]], usable)
        self.assertEqual([(known[1], 'the pair also has a known offset')], skipped)


class TestAnswerSignConvention(_TextureTiles):
    """An image_overlap answer is B's image origin in A's image frame, full-res [dy, dx]; as a known offset
    A -> B it must put B's FixedBoundingBox that far from A's on the arranged tiles."""

    def arranged(self, known):
        return self.tileset(self.right_column_moved((_FAR, 0))).ArrangeTilesWithTranslate(_settings(known))

    @staticmethod
    def origin(tile) -> np.ndarray:
        return np.array([tile.FixedBoundingBox.MinY, tile.FixedBoundingBox.MinX])

    def test_an_answer_places_b_where_its_texture_continues(self):
        # The tiles were cut from one texture at _true_position, so the answer James gives for A=4, B=5
        # (where 5's texture continues 4's) is 5's cut position minus 4's.
        answer = _true_position(5) - _true_position(4)
        for a, b, translate in ((4, 5, answer), (5, 4, -answer)):  # asked either way round
            with self.subTest(a=a, b=b):
                tiles = self.arranged([TileOffset(A=a, B=b, Y=translate[0], X=translate[1])])
                np.testing.assert_allclose(self.origin(tiles[b]) - self.origin(tiles[a]), translate, atol=2.0)
                for tile_id in (2, 8):  # the rest of the moved column comes along
                    np.testing.assert_allclose(self.origin(tiles[tile_id]) - self.origin(tiles[0]),
                                               _true_position(tile_id), atol=2.0)


class TestJoinCheck(_TextureTiles):
    """The check works from the images, whatever groups translate reports."""
    COLUMN_SPLIT: ClassVar[list[list[int]]] = [[0, 1, 3, 4, 6, 7], [2, 5, 8]]

    def check(self, positions, translate_groups=None) -> TranslateReport:
        report = TranslateReport(groups=[list(g) for g in (translate_groups or [list(range(9))])])
        report.check_joins(self.tileset(positions), min_overlap=0.05)
        return report

    def test_a_correct_layout_holds_together(self):
        report = self.check([_true_position(i) for i in range(9)], self.COLUMN_SPLIT)
        self.assertEqual([list(range(9))], report.matched_groups)
        self.assertEqual([], report.joins)
        self.assertFalse(report.needs_review)
        assert report.median_ncc is not None
        self.assertGreater(report.median_ncc, 0.8)

    def test_a_block_placed_wrongly_but_still_overlapping_is_flagged(self):
        # Shifted by a third of a tile: the column still overlaps its neighbours, but the texture
        # no longer continues. Translate calls it one group, as it did on RC3 1637.
        report = self.check(self.right_column_moved((_TILE // 3, 0)))
        self.assertEqual(self.COLUMN_SPLIT, report.matched_groups)
        self.assertEqual(1, len(report.joins))
        self.assertTrue(report.joins[0].flagged)
        self.assertTrue(report.needs_review)
        self.assertIn('does not continue', report.review_reasons[0])

    def test_a_translate_group_that_overlaps_nothing_is_flagged(self):
        report = self.check(self.right_column_moved((_FAR, 0)), self.COLUMN_SPLIT)
        self.assertEqual([], report.joins)
        self.assertTrue(report.needs_review)
        self.assertIn('overlaps no other tile', report.review_reasons[0])

    def test_small_groups_are_reported_but_not_flagged(self):
        # A lone tile split off (a blank resin tile, typically) is not worth a review.
        positions = [_true_position(i) for i in range(9)]
        positions[8] = positions[8] + (_TILE // 3, 0)
        report = self.check(positions)
        self.assertEqual([list(range(8)), [8]], report.matched_groups)
        self.assertEqual(1, len(report.joins))
        self.assertFalse(report.joins[0].flagged)
        self.assertFalse(report.needs_review)

    def test_a_secondary_block_is_flagged_even_without_a_direct_join(self):
        # RC3 1637: the two halves meet only through a strip of poorly matched tiles, so no
        # overlap joins them directly. Far apart here, so there is no join at all.
        with mock.patch.object(translate_report, 'MIN_SECONDARY_BLOCK_TILES', 3):
            report = self.check(self.right_column_moved((_FAR, 0)))
            self.assertEqual([[2, 5, 8]], report.secondary_blocks)
        self.assertTrue(any('Besides its main block of 6 tiles' in r for r in report.review_reasons))

    def test_the_main_translate_group_is_not_flagged_for_a_stray_tile(self):
        # RC3 0633: translate's 848-tile main group "overlapped no other tile" because the one
        # stray tile beside it did not overlap it.
        positions = [_true_position(i) for i in range(9)]
        positions[8] = positions[8] + (_FAR, 0)
        report = self.check(positions, [list(range(8)), [8]])
        self.assertFalse(report.needs_review, report.review_reasons)


class _Overlap:
    """Just the tile IDs _find_seams reads from a TileOverlap."""

    def __init__(self, a: int, b: int):
        self.A = mock.Mock(ID=a)
        self.B = mock.Mock(ID=b)


def _peaks_from(table: dict[tuple[int, int], tuple[float, float, float]]):
    """A seam measure that answers from a table of pair -> (dy, dx, peak ratio); unlisted pairs match nowhere."""
    calls: list[list[tuple[int, int]]] = []

    def measure(seams):
        calls.append([(int(o.A.ID), int(o.B.ID)) for seam in seams for o in seam])
        out = []
        for seam in seams:
            peaks = []
            for o in seam:
                dy, dx, ratio = table.get((int(o.A.ID), int(o.B.ID)), (900.0, -2500.0, 1.05))
                peaks.append(translate_report.SeamPeak(A=int(o.A.ID), B=int(o.B.ID), dy=dy, dx=dx,
                                                       peak_ratio=ratio, ncc=0.5))
            out.append(peaks)
        return out

    measure.calls = calls  # type: ignore[attr-defined]
    return measure


def _never_measured(seams):
    raise AssertionError(f"no seam should be measured: {[[(o.A.ID, o.B.ID) for o in s] for s in seams]}")


class TestSeams(unittest.TestCase):
    """Unmatched overlaps whose tiles match their surroundings but share no matched neighbour.

    A seam is flagged only when the best match of at least two of its overlaps lies cleanly more than
    SEAM_MISPLACED_PX from where the tiles are placed: a low NCC alone is not evidence of misplacement.
    """

    # Two staggered columns, 0-2 and 3-5: each tile overlaps its column neighbours and the two
    # tiles beside it, so every overlapping pair shares a third tile, as in a real capture.
    PAIRS: ClassVar[list[tuple[int, int]]] = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 3), (1, 4), (2, 4), (2, 5)]
    SHIFTED_COLUMN: ClassVar[list[tuple[int, int]]] = [(0, 3), (1, 3), (1, 4), (2, 4), (2, 5)]

    def seams(self, unmatched, measure, pairs=None, tiles=6):
        pairs = self.PAIRS if pairs is None else pairs
        overlaps = [_Overlap(a, b) for a, b in pairs]
        matched = np.array([p not in unmatched for p in pairs])
        scores = np.where(matched, 0.8, 0.05)
        return translate_report._find_seams(overlaps, scores, matched, {t: 0 for t in range(tiles)}, measure)

    def test_a_bland_overlap_between_tiles_that_share_a_neighbour_is_not_a_seam(self):
        self.assertEqual([], self.seams({(1, 3)}, _never_measured))

    def test_a_shifted_column_is_a_seam(self):
        # Column 3-5 slid down a row: every cross-column overlap stops matching, and each one's
        # texture continues a row (~3,400 px) away.
        measure = _peaks_from({p: (3400.0, 0.0, 3.0) for p in self.SHIFTED_COLUMN})
        seams = self.seams(set(self.SHIFTED_COLUMN), measure)
        self.assertEqual(1, len(seams))
        self.assertTrue(seams[0].flagged)
        self.assertEqual(self.SHIFTED_COLUMN, seams[0].pairs)
        self.assertEqual(self.SHIFTED_COLUMN, [(p.A, p.B) for p in seams[0].misplaced_peaks])

    def test_a_line_of_overlaps_that_match_nowhere_is_not_flagged(self):
        # Bland tissue, or two halves of a capture taken far apart: the NCC is low, but no overlap
        # has a clean match anywhere else (Dominic 2616562, 2026-12-10).
        seams = self.seams(set(self.SHIFTED_COLUMN), _peaks_from({}))
        self.assertEqual(1, len(seams))
        self.assertFalse(seams[0].flagged)
        self.assertEqual(5, len(seams[0].peaks))
        self.assertEqual([], seams[0].misplaced_peaks)

    def test_clean_matches_near_the_placement_are_not_evidence(self):
        # Dominic 2616562: the seam overlaps that had a peak sat 50-70 px from it.
        seams = self.seams(set(self.SHIFTED_COLUMN), _peaks_from({p: (40.0, -50.0, 2.5) for p in self.SHIFTED_COLUMN}))
        self.assertFalse(seams[0].flagged)

    def test_one_misplaced_overlap_is_not_enough(self):
        seams = self.seams(set(self.SHIFTED_COLUMN), _peaks_from({(1, 4): (3400.0, 0.0, 3.0)}))
        self.assertFalse(seams[0].flagged)
        self.assertEqual([(1, 4)], [(p.A, p.B) for p in seams[0].misplaced_peaks])

    def test_rc1_0004_2022_layout_is_flagged(self):
        # RC1 0004 as laid out in 2022 (tiles 164/165 over 171/172; 4-connected, diagonals excluded):
        # the four overlaps inside the square do not match. Measured on the real tiles (ds4, block-
        # averaged 4x): 164-165 and 171-172 match cleanly 199 and 183 px from their placement, in
        # opposite directions; 164-171 and 165-172 match nowhere. The rescued layout is within 61 px.
        pairs = [(157, 164), (164, 165), (165, 166), (171, 172), (170, 171), (172, 173),
                 (164, 171), (165, 172), (157, 158), (170, 177)]
        unmatched = {(164, 165), (171, 172), (164, 171), (165, 172)}
        measured = {(164, 165): (21.0, 198.0, 3.16), (171, 172): (-17.0, -182.0, 2.98),
                    (164, 171): (1929.0, -3141.0, 1.09), (165, 172): (346.0, 237.0, 1.06)}
        seams = [s for s in self.seams(unmatched, _peaks_from(measured), pairs, tiles=178) if s.flagged]
        self.assertEqual(1, len(seams))
        self.assertEqual(sorted(unmatched), seams[0].pairs)
        self.assertEqual([(164, 165), (171, 172)], sorted((p.A, p.B) for p in seams[0].misplaced_peaks))

        rescued = {(164, 165): (30.0, 43.0, 3.16), (171, 172): (-46.0, -40.0, 2.98)}
        self.assertFalse(any(s.flagged for s in self.seams(unmatched, _peaks_from(rescued), pairs, tiles=178)))

    def test_only_seams_that_could_be_flagged_are_measured(self):
        measure = _peaks_from({})
        # A square 2 x 3 grid, rows 0-2 and 3-5: (0, 3) and (2, 5) share no tile, so they are two
        # one-overlap seams, and neither is measured.
        pairs = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
        seams = self.seams({(0, 3), (2, 5)}, measure, pairs)
        self.assertEqual(2, len(seams))
        self.assertEqual([], measure.calls)  # type: ignore[attr-defined]

    def test_overlaps_between_different_matched_groups_are_left_to_the_join_check(self):
        overlaps = [_Overlap(a, b) for a, b in self.PAIRS]
        cross = {(0, 3), (1, 3), (1, 4), (2, 4), (2, 5)}
        matched = np.array([p not in cross for p in self.PAIRS])
        groups = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
        self.assertEqual([], translate_report._find_seams(overlaps, np.where(matched, 0.8, 0.05), matched, groups,
                                                          _never_measured))


_BIG_TILE = 256  # image px
_BIG_STEP = 192
_BIG_SCALE = 2.0  # full-res px per image px


class TestSeamImages(unittest.TestCase):
    """The seam rule on real images: a square grid (diagonals excluded) as SerialEM captures it."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='test_seam_images_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)

    def tileset(self, images: dict[int, np.ndarray], positions: dict[int, np.ndarray]):
        """Tiles from *images* (values 0-1) at *positions* (image px, top-left)."""
        shape = np.array((_BIG_TILE, _BIG_TILE)) * _BIG_SCALE
        transforms, paths = [], []
        for tile_id in sorted(images):
            path = os.path.join(self.tmpdir, f'{tile_id:03d}.png')
            Image.fromarray((np.clip(images[tile_id], 0, 1) * 255).astype(np.uint8)).save(path)
            paths.append(path)
            transforms.append(tfactory.CreateRigidTransform(
                target_image_shape=shape, source_image_shape=shape, rangle=0,
                warped_offset=np.asarray(positions[tile_id], dtype=np.float64) * _BIG_SCALE))
        return nornir_imageregistration.mosaic_tileset.Create(transforms=transforms, imagepaths=paths,
                                                              image_to_source_space_scale=_BIG_SCALE)

    @staticmethod
    def texture(size: int, seed: int) -> np.ndarray:
        t = scipy.ndimage.gaussian_filter(np.random.default_rng(seed).random((size, size)), 3.0)
        return (t - t.mean()) / t.std()

    def two_half_grid(self):
        """A 4 x 4 grid captured in two halves, with bland tissue around the centre where they meet.

        Each tile is the tissue under it plus its own exposure's noise; the right half has a
        different gain and offset (the halves were taken ~80 min apart). The bland tissue covers the
        overlaps between the halves in the middle two rows (5-6, 9-10) and the ones between those
        rows in the middle two columns (5-9, 6-10). Those hold almost nothing but noise, so they do
        not match, though every tile is placed right and matches its other neighbours: one seam of
        four overlaps, as on RC1 0004, but bland (Dominic 2616562).
        """
        grid = 4
        size = _BIG_STEP * (grid - 1) + _BIG_TILE
        tissue = self.texture(size, 11)
        yy, xx = np.mgrid[0:size, 0:size]
        dy, dx = np.abs(yy - size / 2.0), np.abs(xx - size / 2.0)
        bland = ((dx < 156) & (dy < 266)) | ((dx < 236) & (dy < 46))
        tissue = np.where(bland, 0.01, 1.0) * tissue
        rng = np.random.default_rng(12)
        images, positions = {}, {}
        for tile_id in range(grid * grid):
            row, col = divmod(tile_id, grid)
            y, x = row * _BIG_STEP, col * _BIG_STEP
            exposure = tissue[y:y + _BIG_TILE, x:x + _BIG_TILE] + \
                0.5 * scipy.ndimage.gaussian_filter(rng.standard_normal((_BIG_TILE, _BIG_TILE)), 1.5)
            gain, offset = (0.1, 0.5) if col < grid // 2 else (0.08, 0.45)
            images[tile_id] = offset + gain * exposure
            positions[tile_id] = np.array([y, x], dtype=np.float64)
        return images, positions

    def test_a_bland_centre_between_two_capture_halves_does_not_flag(self):
        images, positions = self.two_half_grid()
        report = TranslateReport(groups=[list(range(16))])
        report.check_joins(self.tileset(images, positions), min_overlap=0.05)
        self.assertEqual([list(range(16))], report.matched_groups)
        candidates = [s for s in report.seams if len(s.pairs) >= translate_report.MIN_FLAGGED_JOIN_PAIRS]
        # The rule this replaced flagged every one of these on NCC alone.
        self.assertTrue(candidates, report.seams)
        for seam in candidates:
            self.assertEqual(len(seam.pairs), len(seam.peaks))
            self.assertEqual([], seam.misplaced_peaks, seam.peaks)
        self.assertFalse(report.needs_review, report.review_reasons)
        path = os.path.join(self.tmpdir, 'report.json')
        report.save(path)
        with open(path, encoding='utf-8') as f:
            saved = f.read()
        self.assertIn('"peak_ratio"', saved)
        self.assertNotIn('NaN', saved)

    def pair(self, misplacement: float, related: bool = True):
        """Two side-by-side tiles; B is placed *misplacement* image px further right than its texture."""
        texture = self.texture(_BIG_TILE + _BIG_STEP, 21)[:_BIG_TILE]
        a = texture[:, :_BIG_TILE]
        b = texture[:, _BIG_STEP:] if related else self.texture(_BIG_TILE + _BIG_STEP, 22)[:_BIG_TILE, :_BIG_TILE]
        tileset = self.tileset({0: 0.5 + 0.1 * a, 1: 0.5 + 0.1 * b},
                               {0: np.zeros(2), 1: np.array([0.0, _BIG_STEP + misplacement])})
        overlap = mock.Mock(A=tileset[0], B=tileset[1])
        return translate_report._measure_seam([overlap], translate_report.SCORE_DOWNSAMPLE)[0]

    def test_a_misplaced_pair_matches_cleanly_where_its_texture_continues(self):
        peak = self.pair(80.0)  # 160 full-res px
        self.assertTrue(peak.misplaced, peak)
        self.assertAlmostEqual(-80.0 * _BIG_SCALE, peak.dx, delta=translate_report.SCORE_DOWNSAMPLE * _BIG_SCALE)
        self.assertAlmostEqual(0.0, peak.dy, delta=translate_report.SCORE_DOWNSAMPLE * _BIG_SCALE)

    def test_a_pair_placed_right_matches_at_its_placement(self):
        peak = self.pair(0.0)
        self.assertGreaterEqual(peak.peak_ratio, translate_report.SEAM_CLEAN_PEAK_RATIO)
        self.assertLess(peak.distance_px, translate_report.SCORE_DOWNSAMPLE * _BIG_SCALE)
        self.assertFalse(peak.misplaced)

    def test_unrelated_tiles_match_nowhere(self):
        peak = self.pair(0.0, related=False)
        self.assertLess(peak.peak_ratio, translate_report.SEAM_CLEAN_PEAK_RATIO)
        self.assertFalse(peak.misplaced)


class TestOverlapSignificance(unittest.TestCase):

    def test_continuing_texture_is_significant(self):
        texture = scipy.ndimage.gaussian_filter(np.random.default_rng(1).random((40, 200)), 2.0)
        r, p = translate_report._ncc_significance(texture, texture + 0.01 * np.random.default_rng(2).random(texture.shape))
        self.assertGreater(r, 0.9)
        self.assertLess(p, 1e-6)

    def test_smooth_unrelated_texture_is_not_significant_although_its_ncc_can_be_large(self):
        # Heavy smoothing leaves few independent samples, so a sizeable r arises by chance. A test
        # on the pixel count would call most of these matched.
        rng = np.random.default_rng(3)
        p_values = []
        for _ in range(40):
            a = scipy.ndimage.gaussian_filter(rng.random((40, 200)), 8.0)
            b = scipy.ndimage.gaussian_filter(rng.random((40, 200)), 8.0)
            p_values.append(translate_report._ncc_significance(a, b)[1])
        self.assertLessEqual(sum(p < 0.05 for p in p_values), 6)

    def test_flat_or_tiny_crops_are_not_scored(self):
        self.assertTrue(np.isnan(translate_report._ncc_significance(np.ones((20, 20)), np.ones((20, 20)))[0]))
        self.assertTrue(np.isnan(translate_report._ncc_significance(np.zeros((4, 4)), np.zeros((4, 4)))[0]))

    def test_benjamini_hochberg(self):
        p = np.array([0.001, 0.02, 0.04, 0.5, np.nan])
        # Sorted thresholds at 5%: 0.0125, 0.025, 0.0375, 0.05 -> the first two pass.
        np.testing.assert_array_equal([True, True, False, False, False],
                                      translate_report._benjamini_hochberg(p, 0.05))


class TestArrangeTilesWithTranslateFillsTheReport(_TextureTiles):

    def test_the_report_names_the_misjoin(self):
        report = TranslateReport()
        self.tileset(self.right_column_moved((_FAR, 0))).ArrangeTilesWithTranslate(_settings(), report=report)
        self.assertTrue(report.needs_review)
        self.assertEqual(9, report.tile_count)

    def test_a_clean_section_needs_no_review(self):
        report = TranslateReport()
        self.tileset([_true_position(i) for i in range(9)]).ArrangeTilesWithTranslate(_settings(), report=report)
        self.assertFalse(report.needs_review)
        self.assertEqual([9], [len(g) for g in report.groups])


class TestGroupsJoinedAtStageOffsets(_TextureTiles):
    """Groups joined only by stage offsets are reported as they were before the merge, so they do not overlap.

    Docs RC round 39 (2026-12-07): MergeDisconnectedLayoutsWithOffsets merged the groups into the first layout in
    place before report.groups was read, so a 16-tile section reported [[0..15], [4..15]].
    """

    def setUp(self):
        super().setUp()
        # Blank the strip where columns 1 and 2 overlap: those pairs fail the feature score, so the right column is its
        # own group, attached to the rest only by its stage offsets.
        (seam_start, seam_end) = (2 * _STEP, _STEP + _TILE)
        for (tile_id, path) in enumerate(self.paths):
            x0 = int(_true_position(tile_id)[1])
            (start, end) = (max(seam_start - x0, 0), min(seam_end - x0, _TILE))
            if start < end:
                with Image.open(path) as im:
                    pixels = np.asarray(im).copy()
                pixels[:, start:end] = 128
                Image.fromarray(pixels).save(path)

    def test_groups_do_not_overlap(self):
        settings = nornir_imageregistration.settings.TranslateSettings(
            min_overlap=0.05, max_relax_iterations=50, max_translate_iterations=2,
            feature_score_threshold=0.5, use_feature_score=False)
        report = TranslateReport()
        layout, _ = arrange_mosaic.TranslateTiles2(self.tileset([_true_position(i) for i in range(9)]), settings,
                                                   report=report)
        self.assertEqual([[0, 1, 3, 4, 6, 7], [2, 5, 8]], report.groups)
        self.assertEqual(list(range(9)), sorted(layout.nodes))  # the merge itself still joins every tile

    def test_the_graph_names_the_stage_offsets_that_joined_the_groups(self):
        settings = nornir_imageregistration.settings.TranslateSettings(
            min_overlap=0.05, max_relax_iterations=50, max_translate_iterations=2,
            feature_score_threshold=0.5, use_feature_score=False)
        report = TranslateReport()
        layout, _ = arrange_mosaic.TranslateTiles2(self.tileset([_true_position(i) for i in range(9)]), settings,
                                                   report=report)
        stage = [e for e in report.graph if e.source == 'stage-merge']
        self.assertEqual([(1, 2), (4, 5), (7, 8)], sorted((e.A, e.B) for e in stage))
        for edge in stage:
            self.assertEqual((0, 1), (edge.component_A, edge.component_B))
            self.assertEqual((0.0, float(_STEP)), (edge.dy, edge.dx))
            self.assertTrue(np.isnan(edge.weight))
        inside = [e for e in report.graph if e.source != 'stage-merge']
        self.assertEqual(sorted(layout.linked_nodes), sorted((e.A, e.B) for e in inside))
        self.assertTrue(all(e.source == 'measured' and e.component_A == e.component_B for e in inside))


class TestTranslateGraph(_TextureTiles):
    """The report carries the final relaxed graph, written to its own tab-separated file."""

    def translate(self, known=None):
        report = TranslateReport()
        layout, _ = arrange_mosaic.TranslateTiles2(self.tileset(self.right_column_moved((_FAR, 0))),
                                                   _settings(known), report=report)
        return layout, report

    def test_every_edge_of_the_final_layout_is_listed_with_its_weight_and_residual(self):
        layout, report = self.translate([TileOffset(A=1, B=2, Y=0.0, X=float(_STEP))])
        self.assertEqual(sorted(layout.linked_nodes), sorted((e.A, e.B) for e in report.graph))
        by_pair = {(e.A, e.B): e for e in report.graph}
        self.assertEqual('known', by_pair[(1, 2)].source)
        self.assertEqual(1.0, by_pair[(1, 2)].weight)
        self.assertEqual((0.0, float(_STEP)), (by_pair[(1, 2)].dy, by_pair[(1, 2)].dx))
        for (a, b), edge in by_pair.items():
            self.assertEqual(0, edge.component_A)
            self.assertEqual(0, edge.component_B)
            self.assertAlmostEqual(layout.nodes[a].GetWeight(b), edge.weight)
            expected = np.linalg.norm(layout.nodes[b].Position - layout.nodes[a].Position - (edge.dy, edge.dx))
            self.assertAlmostEqual(expected, edge.residual_px)
            if edge.source == 'measured':
                self.assertTrue(np.isfinite(edge.ncc))
                self.assertLess(edge.residual_px, 2.0)

    def test_the_graph_file_round_trips_and_stays_out_of_the_json_report(self):
        _, report = self.translate()
        path = os.path.join(self.tmpdir, 'Translated_Prune_Graph.tsv')
        report.save_graph(path)
        with open(path, encoding='utf-8') as f:
            self.assertEqual('\t'.join(translate_report.GRAPH_COLUMNS), f.readline().rstrip('\n'))
        loaded = translate_report.load_graph(path)
        self.assertEqual([(e.A, e.B, e.source) for e in report.graph], [(e.A, e.B, e.source) for e in loaded])
        for edge, read in zip(report.graph, loaded):
            self.assertAlmostEqual(edge.residual_px, read.residual_px, places=3)
        self.assertNotIn('graph', report.to_dict())

    def test_groups_no_stage_offset_joins_are_linked_at_their_nearest_tiles(self):
        # The moved column overlaps nothing at its stage position, so no stage offset joins it.
        layout, report = self.translate()
        merged = [e for e in report.graph if e.source == 'disconnected-merge']
        self.assertEqual(1, len(merged))
        self.assertNotEqual(merged[0].component_A, merged[0].component_B)
        self.assertTrue(np.isnan(merged[0].weight))
        self.assertAlmostEqual(0.0, merged[0].residual_px)
        self.assertEqual(sorted(layout.linked_nodes), sorted((e.A, e.B) for e in report.graph))


class TestOffsetsFile(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='test_offsets_file_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)

    def test_swapping_the_ids_negates_the_offset(self):
        offset = TileOffset(A=5, B=2, Y=10.0, X=-3.0)
        self.assertEqual((2, 5), offset.ID)
        self.assertEqual((-10.0, 3.0), offset.Offset)

    def test_the_file_round_trips_and_its_header_names_y_first(self):
        path = os.path.join(self.tmpdir, 'offsets.csv')
        offsets = [TileOffset(A=1, B=2, Y=12.5, X=-4.0, Comment='seam'), TileOffset(A=7, B=3, Y=1.0, X=2.0)]
        SaveMosaicOffsets(offsets, path)
        with open(path) as f:
            self.assertEqual(['A', 'B', 'Y', 'X', 'Comment'], f.readline().split())
        loaded = LoadMosaicOffsets(path)
        self.assertEqual(sorted(offsets), loaded)

    def test_a_row_written_b_first_loads_as_the_same_offset(self):
        path = os.path.join(self.tmpdir, 'offsets.csv')
        with open(path, 'w') as f:
            f.write('A B Y X Comment\n7 3 1.0 2.0\n')
        self.assertEqual([TileOffset(A=3, B=7, Y=-1.0, X=-2.0)], LoadMosaicOffsets(path))

    def test_the_checksum_follows_content_not_comments_or_order(self):
        a = [TileOffset(A=1, B=2, Y=12.5, X=-4.0, Comment='x'), TileOffset(A=3, B=4, Y=1.0, X=2.0)]
        b = [TileOffset(A=3, B=4, Y=1.0, X=2.0), TileOffset(A=1, B=2, Y=12.5, X=-4.0)]
        c = [TileOffset(A=1, B=2, Y=12.5, X=-4.5), TileOffset(A=3, B=4, Y=1.0, X=2.0)]
        self.assertEqual(MosaicOffsetsChecksum(a), MosaicOffsetsChecksum(b))
        self.assertNotEqual(MosaicOffsetsChecksum(a), MosaicOffsetsChecksum(c))
        self.assertEqual(MosaicOffsetsChecksum([]), MosaicOffsetsChecksum(None))

    def test_a_no_overlap_row_round_trips_as_nan(self):
        path = os.path.join(self.tmpdir, 'offsets.csv')
        offsets = [TileOffset(A=1, B=2, Y=12.5, X=-4.0), TileOffset.CreateNoOverlap(5, 3)]
        SaveMosaicOffsets(offsets, path)
        with open(path) as f:
            self.assertEqual(['3', '5', 'nan', 'nan', 'no', 'overlap'], f.read().splitlines()[2].split())
        loaded = LoadMosaicOffsets(path)
        self.assertEqual(sorted(offsets), loaded)
        self.assertTrue(loaded[1].IsNoOverlap)
        self.assertEqual((3, 5), loaded[1].ID)

    def test_a_row_with_one_nan_is_refused(self):
        with self.assertRaises(ValueError):
            TileOffset(A=1, B=2, Y=float('nan'), X=3.0)

    def test_no_overlap_rows_change_the_checksum(self):
        base = [TileOffset(A=1, B=2, Y=12.5, X=-4.0)]
        added = base + [TileOffset.CreateNoOverlap(3, 4)]
        other_pair = base + [TileOffset.CreateNoOverlap(3, 5)]
        as_offset = base + [TileOffset(A=3, B=4, Y=0.0, X=0.0)]
        checksums = {MosaicOffsetsChecksum(o) for o in (base, added, other_pair, as_offset)}
        self.assertEqual(4, len(checksums))
        self.assertEqual(MosaicOffsetsChecksum(added),
                         MosaicOffsetsChecksum([TileOffset.CreateNoOverlap(4, 3, Comment='q1'), base[0]]))

    def test_a_saved_report_restores_no_overlap_rows(self):
        report = TranslateReport()
        used = [TileOffset(A=1, B=2, Y=12.5, X=-4.0), TileOffset.CreateNoOverlap(3, 4)]
        report.set_known_offsets(used, [])
        path = os.path.join(self.tmpdir, 'report.json')
        report.save(path)
        with open(path) as f:
            self.assertNotIn('NaN', f.read())
        self.assertEqual(used, load_known_offsets(path))

    def test_a_saved_report_restores_the_offsets_it_used(self):
        report = TranslateReport()
        used = [TileOffset(A=1, B=2, Y=12.5, X=-4.0, Comment='seam')]
        report.set_known_offsets(used, [])
        path = os.path.join(self.tmpdir, 'report.json')
        report.save(path)
        self.assertEqual(used, load_known_offsets(path))


if __name__ == '__main__':
    unittest.main()
