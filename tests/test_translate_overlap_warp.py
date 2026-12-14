"""The warp spot check finds tissue warped between captures; translate tries each overlap's centre window.

Dominic 2616562 (Canto-Soler retina organoid, SerialEM, two capture halves ~82 min apart, 2026-12-11):
across the join between the halves, tiles 13 and 258 line up in the centre of their overlap while the
top and bottom are off in opposite directions. James: "extreme tissue warping between captures ... usually
an indication the tissue is undercooked". His placement is (-85, 3490) full-res; the whole overlap's best
match was (-157, 3499). Translate measures a CENTRE_WINDOW_PX window at the centre of every overlap and keeps
it when its NCC is higher; the warp test is a separate spot check (warp_check).

The synthetic pairs here are two tiles side by side whose shared strip is tall. Tile B sees the tissue
displaced along the strip's short axis by an amount that varies along its length: 0 in the centre third,
and opposite amounts in the two end thirds. One third can be given less pixel noise, so the whole
overlap's best match follows it (13-258: the top third matched best, NCC 0.5 against 0.4, and the whole
overlap's match sat on it).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
import unittest.mock
from typing import Any

import nornir_imageregistration
import numpy as np
import scipy.ndimage
from nornir_imageregistration import arrange_mosaic, masked_correlation, warp_check
from nornir_imageregistration.translate_report import WarpedPair
from PIL import Image

_TILE = 768  # image px
_SCALE = 4.0  # full-res px per image px, as translate at downsample 4
_OVERLAP = 128  # B starts this far before A's right edge
_STEP = _TILE - _OVERLAP


def _tissue(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    field = scipy.ndimage.gaussian_filter(rng.standard_normal(shape), 2.0)
    return field / field.std()


def _displacement(rows: np.ndarray, first: float, last: float, centre: float = 0.0) -> np.ndarray:
    """Displacement (x, image px) per row: *first* in the top third, *centre* in the middle, *last* at the bottom.

    The steps between thirds are smoothed over 40 rows, as tissue does not tear.
    """
    third = _TILE / 3.0
    step = np.where(rows < third, first, np.where(rows < 2 * third, centre, last)).astype(np.float64)
    return scipy.ndimage.gaussian_filter1d(step, 20.0, mode='nearest')


class _Pair(unittest.TestCase):
    """Tiles 0 (A, left) and 1 (B, right) cut from one tissue field; B's view is displaced per row."""

    first: float = 0.0
    last: float = 0.0
    centre: float = 0.0
    noise: float = 0.3  # pixel noise, relative to the tissue's standard deviation
    clear_third: int | None = None  # this third (0 top, 1 centre, 2 bottom) has noise 0.2

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix='test_overlap_warp_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        rng = np.random.default_rng(11)
        pad = 64
        field = _tissue(rng, (_TILE + 2 * pad, _STEP + _TILE + 2 * pad))
        tile_a = field[pad:pad + _TILE, pad:pad + _TILE]
        rows, cols = np.mgrid[0:_TILE, 0:_TILE].astype(np.float64)
        shift = _displacement(rows[:, 0], self.first, self.last, self.centre)[:, None]
        tile_b = scipy.ndimage.map_coordinates(field, [rows + pad, cols + pad + _STEP + shift], order=1)
        self.paths = []
        noise = np.full((_TILE, 1), self.noise)
        if self.clear_third is not None:
            noise[self.clear_third * _TILE // 3:(self.clear_third + 1) * _TILE // 3] = 0.2
        for i, tile in enumerate((tile_a, tile_b)):
            tile = tile + noise * rng.standard_normal(tile.shape)
            tile = (tile - tile.min()) / (tile.max() - tile.min())
            path = os.path.join(self.tmpdir, f'{i:03d}.png')
            Image.fromarray(np.rint(tile * 255).astype(np.uint8)).save(path)
            self.paths.append(path)

    def tileset(self) -> nornir_imageregistration.mosaic_tileset.MosaicTileset:
        shape = np.array((_TILE, _TILE))
        transforms = [nornir_imageregistration.transforms.factory.CreateRigidTransform(
            target_image_shape=shape * _SCALE, source_image_shape=shape * _SCALE, rangle=0,
            warped_offset=np.array((0.0, i * _STEP * _SCALE))) for i in range(2)]
        return nornir_imageregistration.mosaic_tileset.Create(transforms=transforms, imagepaths=self.paths,
                                                              image_to_source_space_scale=_SCALE)

    def measure(self) -> tuple[nornir_imageregistration.layout.Layout, dict, dict]:
        """_FindTileOffsets on the pair, and the warp spot check; returns the layout, failed pairs and warped pairs."""
        overlaps = list(nornir_imageregistration.tile_overlap.IterateTileOverlaps(
            self.tileset(), image_to_source_space_scale=_SCALE, min_overlap=0.05))
        self.assertEqual(1, len(overlaps))
        failed: dict = {}
        layout = arrange_mosaic._FindTileOffsets(overlaps, excess_scalar=1.0, image_to_source_space_scale=_SCALE,
                                                failed_pairs=failed, ncc_by_pair={})
        warped, measured = arrange_mosaic.find_warped_pairs(overlaps, excess_scalar=1.0, downsample=_SCALE)
        self.assertEqual(1, measured)
        return layout, failed, {(w.A, w.B): w for w in warped}

    @staticmethod
    def offset_x(layout: nornir_imageregistration.layout.Layout) -> np.ndarray:
        """B's measured offset from A minus the true centre offset, full-res px."""
        return np.asarray(layout.nodes[0].GetOffset(1)) - np.array((0.0, _STEP * _SCALE))


class TestPartOffsetsMatchTheWhole(unittest.TestCase):
    """masked_find_part_offsets_at_maximum on an undistorted strip gives the whole strip's offset."""

    def test_every_third_finds_the_whole_offset(self) -> None:
        rng = np.random.default_rng(3)
        field = _tissue(rng, (700, 200))
        a = field[50:650, 40:136].astype(np.float32)
        b = field[45:645, 43:139].astype(np.float32)  # B's view starts 5 px above and 3 px right of A's
        valid = np.ones(a.shape, dtype=bool)
        sigmas = masked_correlation.default_bandpass_sigmas(a.shape)
        whole = masked_correlation.masked_find_offset_at_maximum(a, valid, b, valid, bandpass_sigmas=sigmas)
        f, f_valid = masked_correlation.masked_bandpass(a, valid, *sigmas)
        g, g_valid = masked_correlation.masked_bandpass(b, valid, *sigmas)
        parts = masked_correlation.masked_find_part_offsets_at_maximum(
            f, f_valid, g, g_valid, [(0, 200), (200, 400), (400, 600)], 0, [0.25] * 3)
        np.testing.assert_allclose(whole.record.peak, (-5.0, 3.0), atol=0.3)
        for part in parts:
            np.testing.assert_allclose(part.record.peak, whole.record.peak, atol=0.3)
            self.assertGreater(part.ncc, 0.95)


class TestWarpedPair(_Pair):
    """13-258-like: the ends are off in opposite directions and the clearer top third pulls the whole match."""
    first, last = 10.0, -10.0  # image px: the ends 80 full-res px apart, in opposite directions
    noise, clear_third = 1.0, 0

    def test_the_spot_check_finds_the_warp_and_translate_uses_the_centre_window(self) -> None:
        layout, failed, warped = self.measure()
        self.assertEqual({}, failed)
        self.assertEqual([(0, 1)], list(warped))
        pair = warped[(0, 1)]
        self.assertEqual('y', pair.long_axis)
        self.assertGreater(pair.warp_px, arrange_mosaic.WARP_MIN_END_SHIFT_PX)
        # B's top sees the tissue 10 px further right, so it matches A 40 full-res px further right.
        self.assertGreater(pair.first_dx, pair.centre_dx)
        self.assertLess(pair.last_dx, pair.centre_dx)
        truth = np.array((0.0, _STEP * _SCALE))
        whole_error = np.linalg.norm(np.array((pair.whole_dy, pair.whole_dx)) - truth)
        used_error = np.linalg.norm(np.asarray(layout.nodes[0].GetOffset(1)) - truth)
        self.assertGreater(whole_error, arrange_mosaic.WARP_MIN_CENTRE_SHIFT_PX)
        self.assertLess(used_error, 1.0 * _SCALE)
        np.testing.assert_allclose((pair.centre_dy, pair.centre_dx), truth, atol=1.0 * _SCALE)


class TestAnUnwarpedPairIsUnchanged(_Pair):
    first, last = 0.0, 0.0

    def test_no_warp_and_the_whole_overlap_offset(self) -> None:
        layout, failed, warped = self.measure()
        self.assertEqual({}, failed)
        self.assertEqual({}, warped)
        np.testing.assert_allclose(self.offset_x(layout), (0.0, 0.0), atol=0.5 * _SCALE)


class TestAShiftedPairIsNotWarped(_Pair):
    """B's view shifted the same in all thirds: a misplacement translate measures, not a warp."""
    first, last, centre = 6.0, 6.0, 6.0

    def test_no_warp(self) -> None:
        layout, _, warped = self.measure()
        self.assertEqual({}, warped)
        # B sees the tissue 6 px further right, so B belongs 6 image px right of its stage position.
        np.testing.assert_allclose(self.offset_x(layout), (0.0, 6.0 * _SCALE), atol=0.5 * _SCALE)


class TestOverlapIsWarpedRule(unittest.TestCase):
    """overlap_is_warped on stubbed thirds (image px, scale 4): B right of A, long axis y."""

    cut = 0.2  # the section's NCC cut (MATCH_NCC_RATIO x median)

    def thirds(self, first: tuple[float, float], last: tuple[float, float], ncc=(0.5, 0.5, 0.5),
               ratios=(1.2, 1.2, 1.2)) -> arrange_mosaic.OverlapThirds:
        def record(peak: tuple[float, float], n: float, ratio: float | None):
            r = nornir_imageregistration.AlignmentRecord(peak=np.array(peak) + (0.0, 640.0), weight=10.0,
                                                         peak_ratio=ratio)
            r.masked_ncc = n  # type: ignore[attr-defined]
            return r
        return arrange_mosaic.OverlapThirds(0, record(first, ncc[0], ratios[0]), record((0.0, 0.0), ncc[1], ratios[1]),
                                            record(last, ncc[2], ratios[2]))

    def warped(self, thirds: arrange_mosaic.OverlapThirds, reference=None, whole=None) -> bool:
        assert thirds.centre is not None
        if whole is None:  # the whole overlap's match, by default twice the limit from the centre
            whole = nornir_imageregistration.AlignmentRecord(
                peak=np.asarray(thirds.centre.peak) + (0.0, 2 * arrange_mosaic.WARP_MIN_CENTRE_SHIFT_PX / _SCALE),
                weight=10.0)
        return arrange_mosaic.overlap_is_warped(thirds, whole, _SCALE, self.cut, reference)

    def test_rule(self) -> None:
        far = arrange_mosaic.WARP_MIN_END_SHIFT_PX / _SCALE * 0.6  # each end; 1.2 x the limit apart
        self.assertTrue(self.warped(self.thirds((0, -far), (0, far))))
        self.assertFalse(self.warped(self.thirds((0, -far * 0.7), (0, far * 0.7))))
        # Ends further apart than any real warp: an end third matched an artifact (Dominic 2616567, 2819 px).
        huge = arrange_mosaic.WARP_MAX_END_SHIFT_PX / _SCALE * 0.6
        self.assertFalse(self.warped(self.thirds((0, -huge), (0, huge))))
        # ...though centre_third_warp_px, which has no upper limit, still measures it.
        huge_thirds = self.thirds((0, -huge), (0, huge))
        assert huge_thirds.centre is not None
        whole = nornir_imageregistration.AlignmentRecord(
            peak=np.asarray(huge_thirds.centre.peak) + (0.0, 2 * arrange_mosaic.WARP_MIN_CENTRE_SHIFT_PX / _SCALE),
            weight=10.0)
        warp_px = arrange_mosaic.centre_third_warp_px(huge_thirds, whole, _SCALE, self.cut)
        self.assertIsNotNone(warp_px)
        self.assertGreater(warp_px, arrange_mosaic.WARP_MAX_END_SHIFT_PX)
        # Both ends off the same way: not opposite.
        self.assertFalse(self.warped(self.thirds((0, far), (0, 2.5 * far))))
        # A third below the NCC cut is no evidence, even with a clean peak (RC1 0004: false far matches).
        for ncc in ((0.1, 0.5, 0.5), (0.5, 0.1, 0.5), (0.5, 0.5, 0.1)):
            self.assertFalse(self.warped(self.thirds((0, -far), (0, far), ncc=ncc, ratios=(9.0, 9.0, 9.0))))
        # The whole overlap's match at the centre: nothing is reported.
        thirds = self.thirds((0, -far), (0, far))
        assert thirds.centre is not None
        self.assertFalse(self.warped(thirds, whole=thirds.centre))
        near = nornir_imageregistration.AlignmentRecord(
            peak=np.asarray(thirds.centre.peak) + (0.0, 0.9 * arrange_mosaic.WARP_MIN_CENTRE_SHIFT_PX / _SCALE),
            weight=10.0)
        self.assertFalse(self.warped(thirds, whole=near))

    def test_the_sections_usual_pattern_is_removed(self) -> None:
        far = arrange_mosaic.WARP_MIN_END_SHIFT_PX / _SCALE * 0.6
        lens = {0: (np.array((0.0, -far)), np.array((0.0, far))), 1: (np.zeros(2), np.zeros(2))}
        self.assertFalse(self.warped(self.thirds((0, -far), (0, far)), lens))
        self.assertTrue(self.warped(self.thirds((0, -3 * far), (0, 3 * far)), lens))

    def test_the_reference_is_the_median_of_matching_pairs_per_axis(self) -> None:
        pairs = [self.thirds((0, -5.0 - i % 3), (0, 5.0 + i % 3)) for i in range(arrange_mosaic._MIN_WARP_REFERENCE_PAIRS)]
        reference = arrange_mosaic._warp_reference(pairs, self.cut)
        np.testing.assert_allclose(reference[0][0], (0, -6.0))
        np.testing.assert_allclose(reference[0][1], (0, 6.0))
        np.testing.assert_allclose(reference[1][0], (0, 0))  # no pairs on that axis
        # Too few pairs: no reference.
        reference = arrange_mosaic._warp_reference(pairs[:2], self.cut)
        np.testing.assert_allclose(reference[0][0], (0, 0))


def _warped(a: int, b: int, end_shift: float, centre=(0.0, 2560.0)) -> WarpedPair:
    return WarpedPair(A=a, B=b, long_axis='y', centre_dy=centre[0], centre_dx=centre[1], first_dy=0.0,
                      first_dx=centre[1] - end_shift / 2, last_dy=0.0, last_dx=centre[1] + end_shift / 2,
                      whole_dy=0.0, whole_dx=centre[1] + 20.0, end_shift_px=end_shift, warp_px=end_shift,
                      centre_peak_ratio=3.0,
                      first_peak_ratio=2.0, last_peak_ratio=2.0, centre_ncc=0.5, first_ncc=0.3, last_ncc=0.3)


class TestCentreWindow(_Pair):
    """Translate keeps the centre window's offset only when its NCC beats the whole overlap's."""
    first, last = 10.0, -10.0
    noise, clear_third = 1.0, 1  # the centre is the clearest third, so the window scores higher

    def test_the_centre_window_is_used_when_it_scores_higher(self) -> None:
        overlaps = list(nornir_imageregistration.tile_overlap.IterateTileOverlaps(
            self.tileset(), image_to_source_space_scale=_SCALE, min_overlap=0.05))
        o = overlaps[0]
        record = arrange_mosaic.__dict__['__tile_offset_remote'](
            o.A.ImagePath, o.B.ImagePath, o.scaled_overlapping_source_rect_A, o.scaled_overlapping_source_rect_B,
            o.scaled_offset, 1.0)
        self.assertTrue(getattr(record, 'centre_window', False))
        self.assertGreater(record.masked_ncc, record.whole_ncc)
        np.testing.assert_allclose(record.peak, (0.0, _STEP), atol=1.0)

    def test_a_short_overlap_has_no_window(self) -> None:
        with unittest.mock.patch.object(arrange_mosaic, 'CENTRE_WINDOW_PX', _TILE + 1):
            overlaps = list(nornir_imageregistration.tile_overlap.IterateTileOverlaps(
                self.tileset(), image_to_source_space_scale=_SCALE, min_overlap=0.05))
            o = overlaps[0]
            record = arrange_mosaic.__dict__['__tile_offset_remote'](
                o.A.ImagePath, o.B.ImagePath, o.scaled_overlapping_source_rect_A, o.scaled_overlapping_source_rect_B,
                o.scaled_offset, 1.0)
        self.assertFalse(getattr(record, 'centre_window', False))
        self.assertEqual(record.masked_ncc, record.whole_ncc)


class _Overlap:
    def __init__(self, a: int, b: int) -> None:
        self.A, self.B = unittest.mock.Mock(ID=a), unittest.mock.Mock(ID=b)
        self.ID = (a, b)


class TestSelectPairs(unittest.TestCase):
    def test_the_return_seam_and_a_sample_of_the_rest(self) -> None:
        # 100 tiles in rows of 10 (neighbours differ by 1 or 10); 5 return-seam pairs about half the capture apart.
        overlaps = [_Overlap(i, i + 1) for i in range(99)] + [_Overlap(i, i + 10) for i in range(90)]
        overlaps += [_Overlap(i, i + 50) for i in range(5)]
        settings = warp_check.WarpCheckSettings(sample_fraction=0.05, min_sample_pairs=4)
        seam, sampled = warp_check.select_pairs(overlaps, 100, settings)
        self.assertEqual([(i, i + 50) for i in range(5)], [o.ID for o in seam])
        self.assertEqual(round(0.05 * 189), len(sampled))
        self.assertFalse({o.ID for o in seam} & {o.ID for o in sampled})
        self.assertEqual([o.ID for o in sampled], [o.ID for o in warp_check.select_pairs(overlaps, 100, settings)[1]])
        settings.min_sample_pairs = 32
        self.assertEqual(32, len(warp_check.select_pairs(overlaps, 100, settings)[1]))


class TestReportWarpFields(_Pair):
    first, last = 10.0, -10.0

    def test_warning_order_and_json(self) -> None:
        report = warp_check.WarpCheckReport(measured_pairs=12)
        report.set_warped_pairs([_warped(2, 3, 50.0), _warped(0, 1, 90.0)])
        self.assertEqual([(0, 1), (2, 3)], [(w.A, w.B) for w in report.warped_pairs])
        self.assertEqual(1, len(report.capture_warnings))
        self.assertIn('2 of 12 checked overlap(s) show tissue warping', report.capture_warnings[0])
        self.assertIn('undercooked', report.capture_warnings[0])
        data = report.to_dict()
        self.assertEqual(warp_check.REPORT_VERSION, data['version'])
        self.assertEqual(90.0, data['warped_pairs'][0]['warp_px'])
        self.assertIsNone(data['warp_image'])
        report.set_warped_pairs([])
        self.assertEqual([], report.capture_warnings)

    def test_the_overlay_is_written_and_a_stale_one_removed(self) -> None:
        tileset: Any = self.tileset()
        path = os.path.join(self.tmpdir, 'Translated_Prune_Warp.png')
        report = warp_check.WarpCheckReport()
        report.set_warped_pairs([_warped(0, 1, 80.0, centre=(0.0, _STEP * _SCALE))])
        self.assertTrue(report.save_warp_image(path, tileset))
        self.assertEqual('Translated_Prune_Warp.png', report.warp_image)
        with Image.open(path) as image:
            self.assertEqual('RGB', image.mode)
            width, height = image.size
            pixels = np.asarray(image)
        # The overlap (128 px) and that width of each tile on either side, the whole strip's length.
        self.assertEqual((_TILE, 3 * _OVERLAP), (height, width))
        self.assertLess(os.path.getsize(path), 5 * 1024 * 1024)
        # Left of the overlap only A shows (magenta: no green), right of it only B (green only).
        self.assertEqual(0, int(pixels[:, :_OVERLAP - 1, 1].max()))
        self.assertEqual(0, int(pixels[:, 2 * _OVERLAP + 1:, 0].max()))

        report.set_warped_pairs([])
        self.assertFalse(report.save_warp_image(path, tileset))
        self.assertFalse(os.path.exists(path))
        self.assertIsNone(report.warp_image)


if __name__ == '__main__':
    unittest.main()
