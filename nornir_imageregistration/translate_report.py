"""Translate-step report: tile groups, failed pairs, manual offsets used, and a join check.

Translate assembles the mosaic from tile-pair offsets. When stage positions are wrong by more than
the pair search covers, the pairs across a join fail, or are measured at a false peak and kept, and
a block of tiles is attached in the wrong place: on RC3 1637 a 300-tile block was left at its
stage offset, its texture not continuing across the join, and nothing said so. This module records
how the layout was assembled and checks from the images that the final mosaic holds together, so a
bad join is flagged for review instead of shipping silently.

The join check is host-only: it reads tile images from disk and computes NCC with NumPy.

An overlap "matches" when its NCC is significantly above zero. Neighbouring pixels are correlated,
so the test uses the effective sample size of Clifford, Richardson & Hemon (1989, Biometrics 45:123)
rather than the pixel count, and the overlaps of a section are tested together at a false discovery
rate (Benjamini & Hochberg 1995, J. R. Stat. Soc. B 57:289). See docs/publication_notes.md.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from collections.abc import Callable, Iterable
from typing import Any

import nornir_pools
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import stats

import nornir_imageregistration
from nornir_imageregistration import io_retry, masked_correlation
from nornir_imageregistration.settings.mosaic_tile_offset import TileOffset

REPORT_VERSION = 4  # 4: warped_pairs, capture_warnings, warp_image

# Groups smaller than this are reported but never flagged. A blank resin tile or a corner tile
# with too little texture routinely ends up alone; flagging those would bury the joins that matter.
MIN_FLAGGED_GROUP_TILES = 3

# False discovery rate for calling overlaps matched: the conventional 5%, applied over all of a
# section's overlaps (Benjamini-Hochberg). This replaced "NCC at least half the section median"
# (2026-11-19), which left false seams in good sections: RC2 0400 and 0800 each had 6-9 unmatched
# overlaps whose tiles shared no matched neighbour; with the significance test they have none.
MATCH_FDR = 0.05

# Overlap crops are block-averaged by this factor before scoring. NCC only has to tell
# continuing texture from unrelated texture, and the reduction keeps every crop of a large
# section in memory at once (1637 at downsample 4: ~6,000 crops, ~150 MB).
SCORE_DOWNSAMPLE = 4

# Overlaps smaller than this many pixels after reduction are not scored.
MIN_SCORED_PIXELS = 64

# A join is flagged only on at least this many scored overlaps; one weak overlap between two
# small groups is as likely to be low texture as a misplacement.
MIN_FLAGGED_JOIN_PAIRS = 2

# A matched group of at least this many tiles, besides the largest, is a block that does not hold
# together with the rest even when no overlap joins them directly (RC3 1637: the two halves are
# separated by a strip of poorly matched tiles). RC3 0800 has none: 849 of 853 tiles in one group.
MIN_SECONDARY_BLOCK_TILES = 10

# A seam is flagged only when the images say its tiles are misplaced: at least MIN_FLAGGED_JOIN_PAIRS
# of its overlaps have a clean best match (peak ratio at least SEAM_CLEAN_PEAK_RATIO) more than
# SEAM_MISPLACED_PX full-res px from where the two tiles are placed. A low NCC alone is not evidence:
# bland tissue, or the two halves of a capture taken ~80 min apart (Dominic 2616562-66, 2026-12-10),
# lowers it on tiles that are placed right. Calibrated on RC1 0004 with each pair's whole tiles
# searched at SCORE_DOWNSAMPLE: 297 overlaps within 128 px of their peak had peak ratio 1.45-6.4
# (5th percentile 1.97); pairs with no match anywhere (no texture in common) had 1.01-1.11. The
# distance is the rescue skill's misplacement count (">128 px from the best peak"); a relaxed layout
# sits a median 9-14 px from its peaks, and the Dominic seam pairs that had a peak sat 50-70 px off.
SEAM_MISPLACED_PX = 128.0
SEAM_CLEAN_PEAK_RATIO = 1.3

# The whole-tile search scores shifts whose overlap holds at least this fraction of a tile, so a
# block misplaced by most of a tile (RC3 1637: thousands of px) is still found.
SEAM_MIN_OVERLAP_FRACTION = 0.05

# The warp overlay (TranslateReport.save_warp_image) is block-averaged until its longest side is at most
# this many px: ~1 MB as an RGB PNG, small enough to post (the capture watcher puts its URL in Slack).
WARP_IMAGE_MAX_SIDE = 1024

# capture_warnings entries about warping start with this, so set_warped_pairs can replace its own line.
_WARP_WARNING_PREFIX = "Tissue warping:"


@dataclasses.dataclass
class FailedPair:
    """A tile pair whose offset could not be measured on the last pass that tried it."""
    A: int
    B: int
    reason: str


@dataclasses.dataclass
class JoinCheck:
    """Overlaps between two matched groups: by construction none of them match."""
    groups: tuple[int, int]  # indices into TranslateReport.matched_groups
    group_sizes: tuple[int, int]
    pairs: int
    scored_pairs: int
    ncc_median: float | None  # None when every overlap was blank on one side
    flagged: bool


@dataclasses.dataclass
class SeamPeak:
    """Where the best match of a seam overlap lies, searched over the two whole tiles.

    dy, dx: how much further B must move from A than the layout places it for the best match,
    full-res px. peak_ratio: the best match's significance over the next best's (1 when no match
    stands out). ncc: the masked NCC at the best match; None when no shift could be scored (JSON has
    no NaN).
    """
    A: int
    B: int
    dy: float
    dx: float
    peak_ratio: float
    ncc: float | None

    @property
    def distance_px(self) -> float:
        return math.hypot(self.dy, self.dx)

    @property
    def misplaced(self) -> bool:
        """A clean best match more than SEAM_MISPLACED_PX from the placement."""
        return self.peak_ratio >= SEAM_CLEAN_PEAK_RATIO and self.distance_px > SEAM_MISPLACED_PX


@dataclasses.dataclass
class SeamCheck:
    """Unmatched overlaps inside one matched group whose tiles share no matched neighbour.

    In a staggered capture, where tiles are placed right, two overlapping tiles nearly always both
    match some third tile, even when their own overlap is too bland to score: every unmatched overlap
    in RC2 0400 and 0800 (700 of them) has such a neighbour. A row or column shifted against the rest
    breaks that along a line. In a square grid with diagonal overlaps excluded no two neighbours share
    a third, so every bland or low-NCC overlap qualifies; Dominic 2616562 had 29 such seams on a
    correctly placed layout. A seam is therefore flagged only on evidence of misplacement: peaks
    holds the best match of each overlap of a seam with MIN_FLAGGED_JOIN_PAIRS or more, and the
    seam is flagged when that many of them are misplaced (SeamPeak.misplaced). RC1 0004's 2022
    layout has one such seam, 164-165 / 164-171 / 165-172 / 171-172: 164-165 and 171-172 match
    cleanly 199 and 183 px from their placement, the other two match nowhere.
    """
    tiles: list[int]
    pairs: list[tuple[int, int]]
    ncc_median: float
    flagged: bool
    peaks: list[SeamPeak] = dataclasses.field(default_factory=list)

    @property
    def misplaced_peaks(self) -> list[SeamPeak]:
        return [p for p in self.peaks if p.misplaced]


@dataclasses.dataclass
class WarpedPair:
    """A tile pair whose overlap shows the tissue warped between the two captures.

    Translate measured B's offset from A on the first, centre and last third of A's overlap along its long
    axis (``long_axis`` 'y': side-by-side tiles, thirds top to bottom; 'x': vertical neighbours, thirds left
    to right). The centre third aligns while the two end thirds are offset in opposite directions from it
    (arrange_mosaic.overlap_is_warped), so translate used the centre third's offset. Offsets are B's
    centre minus A's centre, full-res px, as in the graph; whole_dy, whole_dx is the whole overlap's
    offset, which translate did not use. end_shift_px = |first - last|; warp_px is the same after removing
    the section's typical end pattern (lens distortion), the amount compared with
    arrange_mosaic.WARP_MIN_END_SHIFT_PX. The centre is measured at full resolution, the ends at
    arrange_mosaic.THIRDS_DOWNSAMPLE.
    """
    A: int
    B: int
    long_axis: str
    centre_dy: float
    centre_dx: float
    first_dy: float
    first_dx: float
    last_dy: float
    last_dx: float
    whole_dy: float
    whole_dx: float
    end_shift_px: float
    warp_px: float
    centre_peak_ratio: float
    first_peak_ratio: float
    last_peak_ratio: float
    centre_ncc: float
    first_ncc: float
    last_ncc: float


GRAPH_COLUMNS = ('A', 'B', 'component_A', 'component_B', 'dy', 'dx', 'weight', 'ncc', 'source', 'residual_px')
"""Columns of the graph sidecar (TranslateReport.save_graph), in file order."""


@dataclasses.dataclass
class GraphEdge:
    """One offset in the graph translate relaxed, or one offset that joined two of its components.

    dy, dx: B's position minus A's that the edge asks for, full-resolution pixels.
    weight: the weight the edge had in relaxation; NaN for the joins, which relaxation never saw.
    ncc: the pair's masked NCC from its last measurement; NaN when not measured or not a measured edge.
    source: ``measured``, ``known`` (a manual offset), ``stage-merge`` (a stage offset used to place one
    component against another) or ``disconnected-merge`` (components no stage offset joined, placed as
    they stood, linked at their nearest tiles).
    residual_px: |(B's final position - A's) - (dy, dx)|.
    component_A, component_B: indices into TranslateReport.groups; equal except for the joins.
    """
    A: int
    B: int
    component_A: int
    component_B: int
    dy: float
    dx: float
    weight: float
    ncc: float
    source: str
    residual_px: float


@dataclasses.dataclass
class TranslateReport:
    """Everything translate knows about how a section's layout was assembled.

    groups are translate's own: tiles linked by measured or known offsets, each group attached to
    the rest by stage offsets. matched_groups come from the images on the final layout: tiles
    linked by overlaps whose texture continues. A large block attached by overlaps that do not
    match is its own matched group however translate grouped it.
    """
    tile_count: int = 0
    image_to_source_space_scale: float = 1.0
    passes: int = 0
    groups: list[list[int]] = dataclasses.field(default_factory=list)
    failed_pairs: list[FailedPair] = dataclasses.field(default_factory=list)
    known_offsets: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    known_offsets_skipped: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    scored_pairs: int = 0
    median_ncc: float | None = None
    matched_groups: list[list[int]] = dataclasses.field(default_factory=list)
    joins: list[JoinCheck] = dataclasses.field(default_factory=list)
    seams: list[SeamCheck] = dataclasses.field(default_factory=list)
    review_reasons: list[str] = dataclasses.field(default_factory=list)
    # Pairs whose overlap shows the tissue warped between captures, worst (largest warp_px) first.
    warped_pairs: list[WarpedPair] = dataclasses.field(default_factory=list)
    # Capture-quality findings for whoever runs the microscope (e.g. a Slack post for a new capture). They
    # do not mean the layout is wrong, so they do not set needs_review.
    capture_warnings: list[str] = dataclasses.field(default_factory=list)
    # File name of the overlay of the worst warped pair (save_warp_image), in the report's folder; None if none.
    warp_image: str | None = None
    # The final relaxed graph; written to its own file by save_graph, not to the JSON report.
    graph: list[GraphEdge] = dataclasses.field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return len(self.review_reasons) > 0

    @property
    def secondary_blocks(self) -> list[list[int]]:
        """Matched groups of MIN_SECONDARY_BLOCK_TILES or more, other than the largest, largest first."""
        return [g for g in self.matched_groups[1:] if len(g) >= MIN_SECONDARY_BLOCK_TILES]

    def set_warped_pairs(self, warped: Iterable[WarpedPair]) -> None:
        """Record the warped pairs, worst first, and the capture warning that names them."""
        self.warped_pairs = sorted(warped, key=lambda w: (-w.warp_px, w.A, w.B))
        self.capture_warnings = [w for w in self.capture_warnings if not w.startswith(_WARP_WARNING_PREFIX)]
        if self.warped_pairs:
            worst = self.warped_pairs[0]
            self.capture_warnings.append(
                f"{_WARP_WARNING_PREFIX} {len(self.warped_pairs)} overlap(s) show tissue warping between captures "
                f"(centre aligned, ends offset in opposite directions); the tissue may be undercooked. Worst: "
                f"tiles {worst.A}-{worst.B}, ends {worst.warp_px:.0f} px apart. Translate placed these pairs "
                f"by the centre third of their overlap.")

    def save_warp_image(self, path: str, tileset: nornir_imageregistration.mosaic_tileset.MosaicTileset) -> bool:
        """Write an overlay of the worst warped pair to *path* and name it in warp_image; delete it if none.

        The pair is shown at its centre-third offset: A magenta, B green, so tissue that lines up is grey
        and tissue that does not is coloured. The crop is the overlap and the same width again of each
        tile beside it, so the misaligned ends are visible. 8-bit RGB PNG, longest side at most
        WARP_IMAGE_MAX_SIDE px. Host-only: reads the two tile images.

        :return: True if an image was written.
        """
        if not self.warped_pairs:
            if os.path.exists(path):
                os.remove(path)
            self.warp_image = None
            return False
        worst = self.warped_pairs[0]
        overlay = _warp_overlay(tileset[worst.A], tileset[worst.B], worst)
        image = Image.fromarray(overlay, mode='RGB')
        _write_with_retry(lambda: image.save(path, optimize=True), path)
        self.warp_image = os.path.basename(path)
        return True

    def set_known_offsets(self, used: Iterable[TileOffset], skipped: Iterable[tuple[TileOffset, str]]) -> None:
        """Record the manual offsets translate applied, and the ones it could not, with why."""
        self.known_offsets = [_tile_offset_to_dict(o) for o in used]
        self.known_offsets_skipped = [dict(_tile_offset_to_dict(o), reason=reason) for o, reason in skipped]

    def check_joins(self, tileset: nornir_imageregistration.mosaic_tileset.MosaicTileset,
                    min_overlap: float | None = None,
                    exclude_diagonal_overlaps: bool = True,
                    score_downsample: int = SCORE_DOWNSAMPLE) -> None:
        """Check on the final tile positions that the mosaic holds together, and set review_reasons.

        Scores every overlap by NCC, links tiles through overlaps that match, and flags any two
        sizeable matched groups that overlap only where the texture does not continue. Also flags
        a translate group that overlaps no other tile, since only its stage position placed it.

        :param tileset: The translated tileset; tiles must carry image paths at the translate level.
        """
        overlaps = list(nornir_imageregistration.tile_overlap.IterateTileOverlaps(
            tileset, image_to_source_space_scale=tileset.image_to_source_space_scale,
            min_overlap=min_overlap, exclude_diagonal_overlaps=exclude_diagonal_overlaps))
        scores, p_values = _score_overlaps(overlaps, score_downsample)
        finite = scores[np.isfinite(scores)]
        self.scored_pairs = int(finite.size)
        self.median_ncc = float(np.median(finite)) if finite.size else None
        self.joins = []
        self.seams = []
        self.review_reasons = []

        matched = _benjamini_hochberg(p_values, MATCH_FDR)
        tile_ids = sorted(int(i) for i in tileset)
        self.matched_groups = _matched_groups(tile_ids, overlaps, matched)
        tile_to_group = {tile_id: i for i, group in enumerate(self.matched_groups) for tile_id in group}

        cross: dict[tuple[int, int], list[float]] = {}
        for overlap, score in zip(overlaps, scores):
            group_a, group_b = tile_to_group[int(overlap.A.ID)], tile_to_group[int(overlap.B.ID)]
            if group_a != group_b:
                cross.setdefault((min(group_a, group_b), max(group_a, group_b)), []).append(float(score))

        for (group_a, group_b), join_scores in sorted(cross.items()):
            join_finite = [s for s in join_scores if math.isfinite(s)]
            median = float(np.median(join_finite)) if join_finite else None
            sizes = (len(self.matched_groups[group_a]), len(self.matched_groups[group_b]))
            flagged = len(join_finite) >= MIN_FLAGGED_JOIN_PAIRS and min(sizes) >= MIN_FLAGGED_GROUP_TILES
            self.joins.append(JoinCheck(groups=(group_a, group_b), group_sizes=sizes, pairs=len(join_scores),
                                        scored_pairs=len(join_finite), ncc_median=median, flagged=flagged))

        self.seams = _find_seams(overlaps, scores, matched, tile_to_group,
                                 lambda seam_overlaps: _seam_peaks(seam_overlaps, score_downsample))

        if self.secondary_blocks:
            self.review_reasons.append(
                f"Besides its main block of {len(self.matched_groups[0])} tiles, the mosaic has blocks of "
                f"{', '.join(str(len(g)) for g in self.secondary_blocks)} tiles that no matching overlap "
                f"connects to it.")

        flagged_joins = sorted((j for j in self.joins if j.flagged), key=lambda j: -min(j.group_sizes))
        if flagged_joins:
            blocks = sorted({g for j in flagged_joins for g in j.groups})
            worst = flagged_joins[0]
            self.review_reasons.append(
                f"The mosaic splits into blocks that overlap only where their texture does not continue "
                f"(block sizes {', '.join(str(len(self.matched_groups[g])) for g in blocks)} tiles). Largest "
                f"join: {worst.group_sizes[0]} and {worst.group_sizes[1]} tiles, median NCC "
                f"{worst.ncc_median:.3f} across {worst.scored_pairs} overlaps, against {self.median_ncc:.3f} "
                f"for the section. A block is probably misplaced; see joins in the report.")

        flagged_seams = sorted((s for s in self.seams if s.flagged), key=lambda s: -len(s.pairs))
        if flagged_seams:
            worst = flagged_seams[0]
            examples = ', '.join(f"{p.A}-{p.B} {p.distance_px:.0f} px" for p in worst.misplaced_peaks[:6])
            self.review_reasons.append(
                f"{sum(len(s.pairs) for s in flagged_seams)} overlaps along "
                f"{len(flagged_seams)} line(s) do not match although both of their tiles match the tiles "
                f"around them, and {sum(len(s.misplaced_peaks) for s in flagged_seams)} of them match "
                f"cleanly more than {SEAM_MISPLACED_PX:.0f} px from where their tiles are placed, so a row "
                f"or column of tiles is probably shifted against its neighbours (largest: "
                f"{len(worst.pairs)} overlaps, median NCC {worst.ncc_median:.3f}, best match off by {examples}). "
                f"See seams in the report.")

        if len(self.groups) > 1:
            # The largest group is the reference the others were placed against; "overlaps no
            # other tile" only means something for the rest (RC3 0633: an 848-tile main group was
            # flagged because the one stray tile beside it did not overlap it).
            largest = max(self.groups, key=len)
            for group in self.groups:
                if group is largest:
                    continue
                members = set(group)
                touches_others = any((int(o.A.ID) in members) != (int(o.B.ID) in members) for o in overlaps)
                if len(group) >= MIN_FLAGGED_GROUP_TILES and not touches_others:
                    self.review_reasons.append(
                        f"A group of {len(group)} tiles overlaps no other tile, so only its stage "
                        f"position placed it and nothing can check it.")

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(dataclasses.replace(self, graph=[]))
        del data['graph']
        data['version'] = REPORT_VERSION
        data['needs_review'] = self.needs_review
        return data

    def save(self, path: str) -> None:
        """Write the report as JSON."""
        text = json.dumps(self.to_dict(), indent=1)

        def write() -> None:
            with open(path, 'w', encoding='utf-8') as report_file:
                report_file.write(text)
        _write_with_retry(write, path)

    def save_graph(self, path: str) -> None:
        """Write the graph as tab-separated text, one edge per row (GRAPH_COLUMNS); NaN is an empty cell."""
        text = '\t'.join(GRAPH_COLUMNS) + '\n' + ''.join(_graph_row(edge) for edge in self.graph)

        def write() -> None:
            with open(path, 'w', encoding='utf-8', newline='\n') as graph_file:
                graph_file.write(text)
        _write_with_retry(write, path)


def _write_with_retry(write: Callable[[], None], path: str) -> None:
    """Run *write*, retrying transient share errors: opening a report file over CIFS can be refused with EAGAIN
    (Dominic 2616563, 2026-12-11: save_graph's open failed and the whole Translate stopped)."""
    io_retry.call_with_io_retry(write, io_retry.WRITE_ATTEMPTS, io_retry.WRITE_BASE_DELAY, path)


def load_graph(path: str) -> list[GraphEdge]:
    """Read a graph file written by TranslateReport.save_graph."""
    edges = []
    with open(path, encoding='utf-8') as graph_file:
        header = graph_file.readline().rstrip('\n').split('\t')
        if tuple(header) != GRAPH_COLUMNS:
            raise ValueError(f"{path} is not a translate graph file: header {header}")
        for line in graph_file:
            a, b, comp_a, comp_b, dy, dx, weight, ncc, source, residual = line.rstrip('\n').split('\t')
            edges.append(GraphEdge(A=int(a), B=int(b), component_A=int(comp_a), component_B=int(comp_b),
                                   dy=_read_graph_number(dy), dx=_read_graph_number(dx),
                                   weight=_read_graph_number(weight), ncc=_read_graph_number(ncc),
                                   source=source, residual_px=_read_graph_number(residual)))
    return edges


def _graph_row(edge: GraphEdge) -> str:
    """One line of the graph file, in GRAPH_COLUMNS order."""
    return '\t'.join((
        str(edge.A), str(edge.B), str(edge.component_A), str(edge.component_B),
        _graph_number(edge.dy, '.3f'), _graph_number(edge.dx, '.3f'),
        _graph_number(edge.weight, '.6g'), _graph_number(edge.ncc, '.4f'),
        edge.source, _graph_number(edge.residual_px, '.3f'))) + '\n'


def _graph_number(value: float, spec: str) -> str:
    return format(value, spec) if math.isfinite(value) else ''


def _read_graph_number(text: str) -> float:
    return float(text) if text else float('nan')


def load_known_offsets(path: str) -> list[TileOffset]:
    """Return the manual offsets a saved report says translate applied, no-overlap rows included."""
    with open(path, encoding='utf-8') as report_file:
        data = json.load(report_file)
    return [TileOffset(A=int(o['A']), B=int(o['B']), Y=o['Y'], X=o['X'], Comment=o.get('comment'))
            for o in data.get('known_offsets', [])]


def _tile_offset_to_dict(offset: TileOffset) -> dict[str, Any]:
    """A known offset for the JSON report; a no-overlap row has Y and X null (JSON has no NaN)."""
    if offset.IsNoOverlap:
        return {'A': int(offset.A), 'B': int(offset.B), 'Y': None, 'X': None, 'no_overlap': True,
                'comment': offset.Comment}
    return {'A': int(offset.A), 'B': int(offset.B), 'Y': float(offset.Y), 'X': float(offset.X),
            'comment': offset.Comment}


def _union_find_groups(tile_ids: Iterable[int], links: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Connected components of *tile_ids* under *links*, largest first."""
    parent = {tile_id: tile_id for tile_id in tile_ids}

    def root(tile_id: int) -> int:
        while parent[tile_id] != tile_id:
            parent[tile_id] = parent[parent[tile_id]]
            tile_id = parent[tile_id]
        return tile_id

    for a, b in links:
        parent[root(a)] = root(b)

    groups: dict[int, list[int]] = {}
    for tile_id in parent:
        groups.setdefault(root(tile_id), []).append(tile_id)
    return sorted((sorted(g) for g in groups.values()), key=lambda group: (-len(group), group[0]))


def _matched_groups(tile_ids: list[int], overlaps: list[Any], matched: NDArray[np.bool_]) -> list[list[int]]:
    """Connected components of tiles linked by matching overlaps, largest first."""
    return _union_find_groups(tile_ids, ((int(o.A.ID), int(o.B.ID)) for o, m in zip(overlaps, matched) if m))


SeamMeasure = Callable[[list[list[Any]]], list[list[SeamPeak]]]
"""Best matches of each seam's overlaps, one list per seam in the order given (_seam_peaks)."""


def _find_seams(overlaps: list[Any], scores: NDArray[np.floating], matched: NDArray[np.bool_],
                tile_to_group: dict[int, int], measure: SeamMeasure) -> list[SeamCheck]:
    """Group the scored, unmatched overlaps inside a matched group whose tiles share no matched neighbour.

    Overlaps that share a tile form one seam. Only a seam of MIN_FLAGGED_JOIN_PAIRS or more overlaps
    can be flagged (one bland overlap is as likely to be low texture, as for a join); *measure* finds
    the best match of each of its overlaps, and the seam is flagged when MIN_FLAGGED_JOIN_PAIRS of
    them are misplaced (SeamPeak.misplaced).
    """
    overlap_by_pair = {(min(int(o.A.ID), int(o.B.ID)), max(int(o.A.ID), int(o.B.ID))): o for o in overlaps}
    neighbours: dict[int, set[int]] = {}
    for overlap, m in zip(overlaps, matched):
        if m:
            a, b = int(overlap.A.ID), int(overlap.B.ID)
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)

    seam_pairs: dict[tuple[int, int], float] = {}
    for overlap, score, m in zip(overlaps, scores, matched):
        a, b = int(overlap.A.ID), int(overlap.B.ID)
        if m or not math.isfinite(score) or tile_to_group[a] != tile_to_group[b]:
            continue
        around_a, around_b = neighbours.get(a, set()), neighbours.get(b, set())
        if around_a and around_b and not (around_a & around_b):
            seam_pairs[(min(a, b), max(a, b))] = float(score)

    seam_tiles = {t for pair in seam_pairs for t in pair}
    seams = []
    for tiles in _union_find_groups(seam_tiles, seam_pairs):
        members = set(tiles)
        pairs = sorted(p for p in seam_pairs if p[0] in members)
        seams.append(SeamCheck(tiles=tiles, pairs=pairs,
                               ncc_median=float(np.median([seam_pairs[p] for p in pairs])), flagged=False))

    candidates = [s for s in seams if len(s.pairs) >= MIN_FLAGGED_JOIN_PAIRS]
    if candidates:
        for seam, peaks in zip(candidates, measure([[overlap_by_pair[p] for p in s.pairs] for s in candidates])):
            seam.peaks = peaks
            seam.flagged = len(seam.misplaced_peaks) >= MIN_FLAGGED_JOIN_PAIRS
    return seams


def _seam_peaks(seams: list[list[Any]], downsample: int) -> list[list[SeamPeak]]:
    """Best match of each seam overlap over its two whole tiles (SeamPeak), one task per seam.

    Host-only. Reads only the tiles of the seams given, once per seam, block-averaged by *downsample*
    as for scoring; a section whose layout is right usually has no seam to measure.
    """
    pool = nornir_pools.GetGlobalMultithreadingPool()
    tasks = [pool.add_task(f"Seam peaks {i}", _measure_seam, seam_overlaps, downsample)
             for i, seam_overlaps in enumerate(seams)]
    return [task.wait_return() for task in tasks]


def _measure_seam(seam_overlaps: list[Any], downsample: int) -> list[SeamPeak]:
    """SeamPeak of each overlap of one seam; each tile image is read once."""
    images: dict[str, NDArray[np.floating]] = {}

    def image(tile: Any) -> NDArray[np.floating]:
        if tile.ImagePath not in images:
            images[tile.ImagePath] = _block_mean(np.asarray(nornir_imageregistration.LoadImage(
                tile.ImagePath, dtype=np.float32, backend='numpy')), downsample)
        return images[tile.ImagePath]

    return [_seam_peak(o, image(o.A), image(o.B), downsample) for o in seam_overlaps]


def _seam_peak(overlap: Any, image_a: NDArray[np.floating], image_b: NDArray[np.floating],
               downsample: int) -> SeamPeak:
    """Best masked-NCC match of B's whole image against A's, compared with where the layout places B.

    Host-only. The tiles are translated only, so the layout's offset of B's image centre from A's is
    the difference of their bounding-box centres; the peak is the same offset measured from the images.
    """
    a_id, b_id = int(overlap.A.ID), int(overlap.B.ID)
    result = masked_correlation.masked_find_offset_at_maximum(image_a, None, image_b, None,
                                                              min_overlap_fraction=SEAM_MIN_OVERLAP_FRACTION)
    if not math.isfinite(result.ncc):
        return SeamPeak(A=a_id, B=b_id, dy=0.0, dx=0.0, peak_ratio=1.0, ncc=None)
    to_full_res = float(overlap.A.image_to_source_space_scale) * max(downsample, 1)
    peak = np.asarray(result.record.peak, dtype=np.float64) * to_full_res
    placed = np.asarray(overlap.B.FixedBoundingBox.Center, dtype=np.float64) - \
        np.asarray(overlap.A.FixedBoundingBox.Center, dtype=np.float64)
    dy, dx = (float(v) for v in peak - placed)
    ratio = result.record.peak_ratio
    return SeamPeak(A=a_id, B=b_id, dy=dy, dx=dx, peak_ratio=1.0 if ratio is None else float(ratio),
                    ncc=float(result.ncc))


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


def _benjamini_hochberg(p_values: NDArray[np.floating], fdr: float) -> NDArray[np.bool_]:
    """True for the p-values called significant at false discovery rate *fdr*; NaN never is."""
    called = np.zeros(p_values.shape, dtype=bool)
    tested = np.flatnonzero(np.isfinite(p_values))
    if tested.size == 0:
        return called
    order = tested[np.argsort(p_values[tested])]
    below = p_values[order] <= fdr * np.arange(1, order.size + 1) / order.size
    if below.any():
        called[order[:np.flatnonzero(below)[-1] + 1]] = True
    return called


def _score_overlaps(overlaps: list[Any], downsample: int) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """NCC of each overlap's two image regions and its one-sided p-value against unrelated texture.

    Both are NaN where either side has no texture. Each tile image is read once, on the thread pool,
    and cut into the reduced crops of all its overlaps; the scores are then computed from the crops.
    """
    if not overlaps:
        return np.zeros(0), np.zeros(0)

    regions: dict[str, list[tuple[int, int, nornir_imageregistration.Rectangle]]] = {}
    for i, overlap in enumerate(overlaps):
        regions.setdefault(overlap.A.ImagePath, []).append((i, 0, overlap.scaled_overlapping_source_rect_A))
        regions.setdefault(overlap.B.ImagePath, []).append((i, 1, overlap.scaled_overlapping_source_rect_B))

    pool = nornir_pools.GetGlobalMultithreadingPool()
    tasks = [pool.add_task(f"Overlap crops {path}", _tile_crops, path, tile_regions, downsample)
             for path, tile_regions in regions.items()]
    crops: list[list[NDArray[np.floating] | None]] = [[None, None] for _ in overlaps]
    for task in tasks:
        for i, side, crop in task.wait_return():
            crops[i][side] = crop

    results = np.array([_ncc_significance(a, b) for a, b in crops], dtype=np.float64).reshape(-1, 2)
    return results[:, 0], results[:, 1]


def _tile_crops(path: str, regions: list[tuple[int, int, nornir_imageregistration.Rectangle]],
                downsample: int) -> list[tuple[int, int, NDArray[np.floating]]]:
    image = nornir_imageregistration.LoadImage(path, dtype=np.float32, backend='numpy')
    out = []
    for i, side, rect in regions:
        y0 = max(0, int(np.rint(rect.BottomLeft[0])))
        x0 = max(0, int(np.rint(rect.BottomLeft[1])))
        y1 = min(image.shape[0], y0 + int(np.rint(rect.Height)))
        x1 = min(image.shape[1], x0 + int(np.rint(rect.Width)))
        out.append((i, side, _block_mean(np.asarray(image[y0:y1, x0:x1]), downsample)))
    return out


def _block_mean(image: NDArray[np.floating], factor: int) -> NDArray[np.floating]:
    if factor <= 1:
        return image.astype(np.float32, copy=False)
    height, width = image.shape[0] // factor, image.shape[1] // factor
    trimmed = image[:height * factor, :width * factor]
    return trimmed.reshape(height, factor, width, factor).mean(axis=(1, 3), dtype=np.float32)


def _autocovariance_sums(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sum of x[i] * x[i + k] for every lag k, from a zero-padded FFT (so lags do not wrap)."""
    shape = (2 * x.shape[0], 2 * x.shape[1])
    spectrum = np.fft.rfft2(x, shape)
    return np.fft.irfft2(spectrum * np.conj(spectrum), shape)


def _ncc_significance(a: NDArray[np.floating] | None, b: NDArray[np.floating] | None) -> tuple[float, float]:
    """NCC of two crops and its one-sided p-value under "unrelated texture"; (NaN, NaN) when unscorable.

    Clifford, Richardson & Hemon (1989): with both images autocorrelated, the variance of r under
    independence is sum_k C_a(k) C_b(k) / N_k divided by (N var_a var_b)^2, with C the autocovariance
    sums and N_k the pixel pairs at lag k; the effective sample size is 1 + 1 / var(r). r is tested
    with a t statistic on Neff - 2 degrees of freedom.
    """
    if a is None or b is None:
        return float('nan'), float('nan')
    height = min(a.shape[0], b.shape[0])
    width = min(a.shape[1], b.shape[1])
    if height * width < MIN_SCORED_PIXELS:
        return float('nan'), float('nan')

    centred_a = a[:height, :width].astype(np.float64) - a[:height, :width].mean()
    centred_b = b[:height, :width].astype(np.float64) - b[:height, :width].mean()
    sum_aa, sum_bb = float((centred_a * centred_a).sum()), float((centred_b * centred_b).sum())
    if sum_aa <= 0 or sum_bb <= 0:
        return float('nan'), float('nan')
    r = float((centred_a * centred_b).sum() / math.sqrt(sum_aa * sum_bb))

    lag_counts = np.rint(_autocovariance_sums(np.ones_like(centred_a)))
    has_pairs = lag_counts > 0
    products = _autocovariance_sums(centred_a) * _autocovariance_sums(centred_b)
    var_r = float(np.sum(products[has_pairs] / lag_counts[has_pairs])) / (sum_aa * sum_bb)
    if not var_r > 0:
        return r, float('nan')
    dof = max(1.0 / var_r - 1.0, 1.0)  # Neff - 2
    t = r * math.sqrt(dof / max(1.0 - r * r, 1e-12))
    return r, float(stats.t.sf(t, dof))
