"""Warp spot check: does the tissue warp between captures where the stage returns to exposed overlaps?

SerialEM captures a section from the centre outward in two halves. Where the halves meet, the stage returns
to overlaps the beam exposed one half-capture earlier (about 82 min on the Dominic organoid capture), and
undercooked tissue can warp in between: the centre of such an overlap lines up while its ends are offset in
opposite directions. James (2026-12-12): the warp test "is only done on the center seam and maybe 5% of the
remaining seams. It does not need to consume a lot of CPU. It is a spot check step ... its own pipeline that
runs on translate .mosaic files with configurable parameters."

The return seam is found from the tile numbers, which follow capture order: neighbours within one half were
captured close together, while the two tiles of a return-seam overlap are about half the capture apart.
The check measures every return-seam overlap and a sample of the rest, which also supplies the section's
typical end pattern (lens distortion) that arrange_mosaic.find_warped_pairs removes.

Host-only: reads tile images from disk.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import random
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

import nornir_imageregistration
from nornir_imageregistration import arrange_mosaic
from nornir_imageregistration.translate_report import WarpedPair, _write_with_retry

REPORT_VERSION = 1

# The warp overlay (WarpCheckReport.save_warp_image) is block-averaged until its longest side is at most
# this many px: ~1 MB as an RGB PNG, small enough to post (the capture watcher puts its URL in Slack).
WARP_IMAGE_MAX_SIDE = 1024

# capture_warnings entries about warping start with this.
WARP_WARNING_PREFIX = "Tissue warping:"


@dataclasses.dataclass
class WarpCheckSettings:
    """What the spot check measures.

    seam_index_gap_fraction: an overlap is on the return seam when its two tile numbers differ by at least
        this fraction of the tile count (capture order; within a half, neighbours differ by about a row).
    sample_fraction: the fraction of the other overlaps measured too, chosen at random with *seed*.
    min_sample_pairs: at least this many other overlaps are sampled (when there are that many), so the
        section's typical end pattern can be estimated (arrange_mosaic._MIN_WARP_REFERENCE_PAIRS per axis).
    excess_scalar, mask_extrema, min_overlap: as translate's settings of the same name.
    """
    seam_index_gap_fraction: float = 0.25
    sample_fraction: float = 0.05
    min_sample_pairs: int = 32
    seed: int = 0
    excess_scalar: float = 1.0
    mask_extrema: bool = True
    min_overlap: float | None = None


@dataclasses.dataclass
class WarpCheckReport:
    """What the spot check found. capture_warnings are for whoever runs the microscope (the capture watcher
    posts them); they do not mean the layout is wrong."""
    tile_count: int = 0
    overlaps: int = 0
    seam_pairs: int = 0
    sampled_pairs: int = 0
    measured_pairs: int = 0
    # Worst (largest warp_px) first.
    warped_pairs: list[WarpedPair] = dataclasses.field(default_factory=list)
    capture_warnings: list[str] = dataclasses.field(default_factory=list)
    # File name of the overlay of the worst warped pair (save_warp_image), in the report's folder; None if none.
    warp_image: str | None = None

    def set_warped_pairs(self, warped: list[WarpedPair]) -> None:
        """Record the warped pairs, worst first, and the capture warning that names them."""
        self.warped_pairs = sorted(warped, key=lambda w: (-w.warp_px, w.A, w.B))
        self.capture_warnings = [w for w in self.capture_warnings if not w.startswith(WARP_WARNING_PREFIX)]
        if self.warped_pairs:
            worst = self.warped_pairs[0]
            self.capture_warnings.append(
                f"{WARP_WARNING_PREFIX} {len(self.warped_pairs)} of {self.measured_pairs} checked overlap(s) show "
                f"tissue warping between captures (centre aligned, ends offset in opposite directions); the tissue "
                f"may be undercooked. Worst: tiles {worst.A}-{worst.B}, ends {worst.warp_px:.0f} px apart.")

    def save_warp_image(self, path: str, tileset: nornir_imageregistration.mosaic_tileset.MosaicTileset) -> bool:
        """Write an overlay of the worst warped pair to *path* (A magenta, B green, at its centre-third offset)
        and name it in warp_image; delete a stale one when there is none. Host-only.

        :return: True if an image was written.
        """
        if not self.warped_pairs:
            if os.path.exists(path):
                os.remove(path)
            self.warp_image = None
            return False
        worst = self.warped_pairs[0]
        image = Image.fromarray(_warp_overlay(tileset[worst.A], tileset[worst.B], worst), mode='RGB')
        _write_with_retry(lambda: image.save(path, optimize=True), path)
        self.warp_image = os.path.basename(path)
        return True

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data['version'] = REPORT_VERSION
        return data

    def save(self, path: str) -> None:
        """Write the report as JSON."""
        text = json.dumps(self.to_dict(), indent=1)

        def write() -> None:
            with open(path, 'w', encoding='utf-8') as report_file:
                report_file.write(text)
        _write_with_retry(write, path)


def select_pairs(overlaps: list[Any], tile_count: int,
                 settings: WarpCheckSettings) -> tuple[list[Any], list[Any]]:
    """(return-seam overlaps, sampled other overlaps), each in input order."""
    gap = settings.seam_index_gap_fraction * tile_count
    seam = [o for o in overlaps if abs(int(o.A.ID) - int(o.B.ID)) >= gap]
    seam_ids = {o.ID for o in seam}
    rest = [o for o in overlaps if o.ID not in seam_ids]
    count = min(len(rest), max(settings.min_sample_pairs, round(settings.sample_fraction * len(rest))))
    chosen = set(random.Random(settings.seed).sample(range(len(rest)), count))
    return seam, [o for i, o in enumerate(rest) if i in chosen]


def check_tileset(tileset: nornir_imageregistration.mosaic_tileset.MosaicTileset,
                  settings: WarpCheckSettings | None = None) -> WarpCheckReport:
    """Spot-check a placed tileset (tiles at their translate positions) for tissue warping."""
    if settings is None:
        settings = WarpCheckSettings()
    overlaps = arrange_mosaic.GenerateTileOverlaps(tileset, min_overlap=settings.min_overlap,
                                                   exclude_diagonal_overlaps=True).generated_overlaps
    seam, sampled = select_pairs(overlaps, len(tileset), settings)
    warped, measured = arrange_mosaic.find_warped_pairs(seam + sampled, settings.excess_scalar,
                                                        tileset.image_to_source_space_scale, settings.mask_extrema)
    report = WarpCheckReport(tile_count=len(tileset), overlaps=len(overlaps), seam_pairs=len(seam),
                             sampled_pairs=len(sampled), measured_pairs=measured)
    report.set_warped_pairs(warped)
    print(f"Warp check: {len(seam)} return-seam and {len(sampled)} sampled overlap(s) of {len(overlaps)}; "
          f"{len(report.warped_pairs)} warped")
    return report


def check_mosaic(mosaic_path: str, tile_dir: str, image_to_source_space_scale: float, report_path: str,
                 warp_image_path: str | None = None, settings: WarpCheckSettings | None = None) -> WarpCheckReport:
    """Spot-check a translate .mosaic for tissue warping; write the report (and the overlay of the worst pair).

    :param tile_dir: The folder of the tile images the mosaic names, at *image_to_source_space_scale*.
    """
    tileset = nornir_imageregistration.mosaic_tileset.CreateFromMosaic(mosaic_path, tile_dir,
                                                                       image_to_source_space_scale)
    report = check_tileset(tileset, settings)
    if warp_image_path is not None:
        report.save_warp_image(warp_image_path, tileset)
    report.save(report_path)
    return report


def _warp_overlay(tile_a: Any, tile_b: Any, warped: WarpedPair) -> NDArray[np.uint8]:
    """RGB overlay of two tiles placed at the warped pair's centre-third offset: A magenta, B green.

    Host-only (reads the tile images). Crops to the overlap plus the overlap's width of each tile on either
    side across the long axis; each tile is stretched between its 1st and 99th percentile in the crop.
    """
    image_a = np.asarray(nornir_imageregistration.LoadImage(tile_a.ImagePath, dtype=np.float32, backend='numpy'))
    image_b = np.asarray(nornir_imageregistration.LoadImage(tile_b.ImagePath, dtype=np.float32, backend='numpy'))
    scale = float(tile_a.image_to_source_space_scale)
    centre_offset = np.array((warped.centre_dy, warped.centre_dx)) / scale
    # B's origin in A's image frame: A's centre + offset - B's own centre.
    origin_b = np.rint(np.asarray(image_a.shape) / 2.0 + centre_offset - np.asarray(image_b.shape) / 2.0).astype(int)
    lo = np.maximum((0, 0), origin_b)
    hi = np.minimum(image_a.shape, origin_b + np.asarray(image_b.shape))
    if np.any(hi <= lo):
        lo, hi = np.zeros(2, dtype=int), np.asarray(image_a.shape)
    short = 1 if warped.long_axis == 'y' else 0
    width = int(hi[short] - lo[short])
    lo[short] = max(min(0, origin_b[short]), lo[short] - width)
    hi[short] = min(max(image_a.shape[short], origin_b[short] + image_b.shape[short]), hi[short] + width)

    shape = tuple(int(v) for v in hi - lo)
    channels = []
    for image, origin in ((image_a, np.zeros(2, dtype=int)), (image_b, origin_b)):
        canvas = np.full(shape, np.nan, dtype=np.float32)
        c0 = np.maximum(lo, origin)
        c1 = np.minimum(hi, origin + np.asarray(image.shape))
        if np.all(c1 > c0):
            canvas[c0[0] - lo[0]:c1[0] - lo[0], c0[1] - lo[1]:c1[1] - lo[1]] =                 image[c0[0] - origin[0]:c1[0] - origin[0], c0[1] - origin[1]:c1[1] - origin[1]]
        covered = np.isfinite(canvas)
        if covered.any():
            low, high = np.percentile(canvas[covered], (1, 99))
            canvas = np.clip((canvas - low) / max(float(high - low), 1e-6), 0.0, 1.0)
        channels.append(np.where(covered, canvas, 0.0))
    rgb = np.stack((channels[0], channels[1], channels[0]), axis=-1)
    factor = math.ceil(max(shape) / WARP_IMAGE_MAX_SIDE)
    if factor > 1:
        height, width = shape[0] // factor, shape[1] // factor
        rgb = rgb[:height * factor, :width * factor].reshape(height, factor, width, factor, 3).mean(axis=(1, 3))
    return np.rint(rgb * 255.0).astype(np.uint8)
