"""
Created on Jul 10, 2012

@author: Jamesan
"""

import collections
import itertools
import math
import typing
from typing import Any, Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

import nornir_imageregistration
from nornir_imageregistration import cp
from nornir_imageregistration.layout import Layout
import nornir_imageregistration.masked_correlation
import nornir_imageregistration.type_info
import nornir_pools
import nornir_shared.prettyoutput

from nornir_imageregistration.settings.mosaic_tile_offset import TileOffset
from nornir_imageregistration.tile_overlap import TileOverlap
from nornir_imageregistration.mosaic_tileset import MosaicTileset
from nornir_imageregistration.tile import Tile
from nornir_imageregistration.translate_report import FailedPair, GraphEdge, TranslateReport, WarpedPair

MATCH_NCC_RATIO = 0.5
"""A measured tile offset is a match only if its masked NCC is at least this fraction of the section's
median. Set from the measured NCC / median of RC1_Crush sections 3 and 4 (ds4, crushed 8-bit):
true matches 0.74-1.10 (lowest: the 530-610 recapture tiles of section 4), seam pairs with no
match anywhere in the overlap 0.13-0.20, and the spurious peaks of section 3's damaged region
(rows 24-41, measured from a drifting layout in later passes) up to 0.59; at 0.5 those spurious
links pulled the 21-30 column 250-800 px off its confident pairs. See _FindTileOffsets.
Measured on ds4 tiles quantized at the level-1 step; since 2026-12-03 ds4 has its own finer step
(noise_crush.level_params), so the ratio needs re-measuring on rebuilt RC1_Crush 3 and 4.
A pair below this cut is still a match when its peak is clean (MATCH_CLEAN_PEAK_RATIO)."""

MATCH_CLEAN_PEAK_RATIO = 1.5
"""A measured tile offset whose NCC is below the MATCH_NCC_RATIO cut is still a match when its peak stands
out: its significance is at least this many times the best significance outside the peak's 7 x 7 px
neighbourhood (the record's peak_ratio). The NCC cut alone measures how much texture the two tiles share,
not whether their best shift is unique: on low-texture, noisy tissue (Dominic's Canto-Soler organoid,
OneView 4096 px tiles, section median 0.218) 48 of 68 seam pairs failed and were left at stage offsets
that backlash had shifted 150-300 full-res px, although the translate report found clean matches for
them; a synthetic copy of that pattern (test_translate_clean_peak_low_ncc.py) fails on the NCC cut
alone. Calibrated on translate's own measurement (ds4, excess 1.0, band-pass + masked NCC):
pairs that fail the NCC cut and match nowhere had peak ratios 1.01-1.37 (RC1 0004, 14 pairs, 221-2946 px
from the final layout) and 1.22-1.31 (RPC3 0400, 3 pairs); kept pairs that agree with the final layout
had a 5th percentile of 1.91 (RC1 0004, 1588 pairs) and 1.64 (RPC3 0400); synthetic low-texture pairs
with true NCC 0.09-0.19 had 2.1-2.6, and unrelated tiles 1.00-1.12. Bland or no-match pairs have a
flat significance surface (ratio near 1), so they still fail."""

CENTRE_WINDOW_PX = 256
"""Translate also measures a window this long (px of the images it correlates) from the centre of each pair's
overlap along its long axis, across the overlap's full width, when the overlap is at least that long, and uses
the window's offset when its NCC r is higher than the whole overlap's. James (2026-12-12): "When an overlap is
found, use the center 1/3, if it is at least 256px in one dimension, and see if a higher score can be
obtained. If it can, use that offset." and then "Just take a 256px window from the center if it will fit."
When the tissue warped between two captures (the stage returning to overlaps already exposed to the beam),
the centre of the overlap lines up while its ends are off in opposite directions, and the whole overlap's
best match is pulled toward one end (Dominic 2616562 13-258: whole (-152, 3502), centre third (-84, 3491),
James's placement (-85, 3490)). The score is r, not the weight atanh(r) * sqrt(n), which grows with area and
so would almost never favour the window."""

WARP_MIN_END_SHIFT_PX = 40.0
"""A pair is warped only when its two end thirds, after the section's typical pattern is removed, differ by
more than this (full-res px) and point in opposite directions from the centre third. The pattern removed is
the section's median end-minus-centre shift per axis (_warp_reference): lens distortion alone gave every
side-by-side Dominic pair (2616562, OneView 4096 px tiles) ends about 50 px apart. Calibrated at ds8 thirds
(THIRDS_DOWNSAMPLE): after that subtraction, pairs within one capture half had p99 42 and max 51 (Dominic,
430 pairs), and all pairs on RC1 0004 with three matching thirds had a max of 52 (axis 1); pairs across the
join of the two capture halves, captured about 82 min apart, had p50 71 and p90 90 (27 pairs). The
centre-shift test below, not this one, keeps RC1's 41-52 px pairs out: their whole-overlap match sat
within 26 px of the centre third."""

WARP_MAX_END_SHIFT_PX = 1000.0
"""Ends further apart than this (full-res px) are a false match of an end third, not warping: the pair is
not reported. Real warping on Dominic 2616562-68 (1.7.55,
2026-12-11) gave 41-163 px across 90 pairs; the two pairs above it, 2245 and 2819 px on 2616567, had end
thirds matching a straight dark line through the overlap (a tile-edge or fold artifact) with flat peaks
(ratios 1.01-1.09)."""

WARP_MIN_CENTRE_SHIFT_PX = 32.0
"""A pair is reported warped only when the whole overlap's match lies more than this (full-res px) from the
centre third's. On
RC1 0004 (and RPC3 0400) no pair passes both tests, so they translate byte-identically. On Dominic 2616562
22 of 23 join pairs' whole match lay 34-97 px from the centre (9-254: 4) (13-258: 77; James placed it at (-85, 3490),
the centre third measured (-81, 3491), the whole overlap (-157, 3504))."""

THIRDS_DOWNSAMPLE = 2
"""The warp spot check (find_warped_pairs) measures a pair's three thirds on its band-passed overlap
block-averaged by this factor (at ds4, ds8). Full-resolution thirds for every pair took Dominic 2616562 (482 tiles) from 214 s to
373 s; at ds8 it took 229-231 s."""

_MIN_WARP_REFERENCE_PAIRS = 8
"""A section's typical end-third pattern (_warp_reference) is taken from at least this many pairs of one axis."""

_MIN_THIRD_LENGTH = 16
"""An overlap region shorter than three times this (image px) along its long axis is not split into thirds."""


class OverlapThirds(typing.NamedTuple):
    """One pair's offset measured on the centre third and the two end thirds of A's overlap, along its long axis.

    Each is a record as translate keeps it (peak = B's offset from A in image px, weight = significance,
    ``masked_ncc``), or None when that third had no valid shift. ``axis`` is the long axis (0: the
    overlap is a tall strip of two side-by-side tiles, the thirds are its top, middle and bottom rows;
    1: vertical neighbours, left, middle and right columns); ``first`` is the top or left third.
    """
    axis: int
    first: nornir_imageregistration.AlignmentRecord | None
    centre: nornir_imageregistration.AlignmentRecord | None
    last: nornir_imageregistration.AlignmentRecord | None


TileOverlapDetails = collections.namedtuple('TileOverlapDetails',
                                            'overlap_ID iTile overlapping_rect')

TileToOverlap = collections.namedtuple('TileToOverlap',
                                       'iTile tile_overlap')

TileOverlapFeatureScore = collections.namedtuple('TileOverlapFeatureScore',
                                                 'overlap_ID iTile image feature_score')

# A known (manual) offset outweighs every measured offset by this factor. Relaxation moves each
# node toward the weight-averaged pull of its springs, so this lets a known offset dominate the
# pull on its two tiles without making the solve degenerate.
KNOWN_OFFSET_WEIGHT_SCALE = 10.0


def _known_offset_links(known_offsets: Iterable[Any] | None,
                        tileset: MosaicTileset) -> tuple[list[TileOffset], list[tuple[TileOffset, str]]]:
    """Split the configured known offsets into those translate can apply and those it cannot.

    A no-overlap row (TileOffset.IsNoOverlap) for a pair that also has a known offset contradicts it and is
    skipped; the offset is kept.
    """
    usable: list[TileOffset] = []
    skipped: list[tuple[TileOffset, str]] = []
    offsets = [TileOffset.FromValue(value) for value in known_offsets or []]
    with_offset = {o.ID for o in offsets if not o.IsNoOverlap}
    for offset in offsets:
        missing = [tile_id for tile_id in (offset.A, offset.B) if tile_id not in tileset]
        if missing:
            skipped.append((offset, f"tile(s) {missing} not in the mosaic"))
        elif offset.A == offset.B:
            skipped.append((offset, "both IDs name the same tile"))
        elif offset.IsNoOverlap and offset.ID in with_offset:
            skipped.append((offset, "the pair also has a known offset"))
        else:
            usable.append(offset)

    for offset, reason in skipped:
        nornir_shared.prettyoutput.LogErr(
            f"Known offset {offset.A} -> {offset.B} ignored: {reason}.")

    return usable, skipped


def _apply_known_offsets(layout: Layout, known_offsets: Sequence[TileOffset], tileset: MosaicTileset) -> None:
    """Set each known offset as a spring, replacing any measured offset for that pair.

    Weights are capped at 1 (LayoutPosition.WeightedNetTensionVector asserts it), so the measured
    weights are scaled down instead and the known offsets take weight 1. Relaxation normalizes
    weights per node, so the scaling changes nothing for a node without a known offset.

    A no-overlap row removes the pair's measured spring instead: the two tiles do not overlap, so
    whatever translate measured between them is a false match.
    """
    for offset in known_offsets:
        if offset.IsNoOverlap:
            layout.RemoveOverlap((offset.A, offset.B))

    known_offsets = [offset for offset in known_offsets if not offset.IsNoOverlap]
    if not known_offsets:
        return

    for node in layout.nodes.values():
        if not node.IsIsolated:
            node.Weights = node.Weights / KNOWN_OFFSET_WEIGHT_SCALE

    for offset in known_offsets:
        for tile_id in (offset.A, offset.B):
            if not layout.Contains(tile_id):
                layout.CreateNode(tile_id, tileset[tile_id].FixedBoundingBox.Center)

        layout.SetOffset(offset.A, offset.B, np.asarray(offset.Offset, dtype=np.float64), 1.0)


def _final_graph(layout: Layout, groups: Sequence[Sequence[int]], known_offsets: Sequence[TileOffset],
                 ncc_by_pair: dict[tuple[int, int], float], stage_merge_keys: Sequence[tuple[int, int]],
                 stage_offsets: dict[tuple[int, int], Any]) -> list[GraphEdge]:
    """The edges of translate's final layout, plus the stage offsets that joined its components.

    Reads only what translate already holds: no image is read and nothing is measured. Edges inside a
    component carry the weight they had in relaxation; an edge between components is the nearest-tile
    link MergeDisconnectedLayouts adds after relaxation, so it has no weight.

    :param groups: TranslateReport.groups; a tile's component is the index of its group.
    """
    component = {int(tile_id): i for i, group in enumerate(groups) for tile_id in group}
    known_pairs = {(min(int(o.A), int(o.B)), max(int(o.A), int(o.B))) for o in known_offsets if not o.IsNoOverlap}
    nan = float('nan')

    def residual(a: int, b: int, offset: NDArray[np.floating]) -> float:
        return float(np.linalg.norm(layout.nodes[b].Position - layout.nodes[a].Position - offset))

    edges: list[GraphEdge] = []
    for row in nornir_imageregistration.layout.OffsetsSortedByWeight(layout):
        a, b = int(row[0]), int(row[1])
        offset = np.asarray(row[2:4], dtype=np.float64)
        comp_a, comp_b = component.get(a, -1), component.get(b, -1)
        if comp_a != comp_b:
            source, weight, ncc = 'disconnected-merge', nan, nan
        elif (a, b) in known_pairs:
            source, weight, ncc = 'known', float(row[4]), nan
        else:
            source, weight, ncc = 'measured', float(row[4]), ncc_by_pair.get((a, b), nan)
        edges.append(GraphEdge(A=a, B=b, component_A=comp_a, component_B=comp_b, dy=float(offset[0]),
                               dx=float(offset[1]), weight=weight, ncc=ncc, source=source,
                               residual_px=residual(a, b, offset)))

    for key in stage_merge_keys:
        a, b = int(key[0]), int(key[1])
        offset = np.asarray(stage_offsets[key], dtype=np.float64)
        edges.append(GraphEdge(A=a, B=b, component_A=component.get(a, -1), component_B=component.get(b, -1),
                               dy=float(offset[0]), dx=float(offset[1]), weight=nan, ncc=nan,
                               source='stage-merge', residual_px=residual(a, b, offset)))

    edges.sort(key=lambda e: (e.component_A, e.component_B, e.A, e.B))
    return edges


def CreateTileToOverlapsDict(tile_overlaps: dict[Any, TileOverlap] | Sequence[TileOverlap]) -> \
        collections.defaultdict[int, dict[int, TileToOverlap]]:
    """
    Returns a dictionary containing a list of tuples with (TileIndex, OverlapObject)
    TileIndex records if the tile is the first or second tile (A or B)
    described in the overlap object
    """

    if isinstance(tile_overlaps, dict):
        tile_overlaps = list(tile_overlaps.values())

    tile_to_overlaps_dict = collections.defaultdict(dict)
    for tile_overlap in tile_overlaps:
        tile_to_overlaps_dict[tile_overlap.A.ID][tile_overlap.ID] = TileToOverlap(iTile=0, tile_overlap=tile_overlap)
        tile_to_overlaps_dict[tile_overlap.B.ID][tile_overlap.ID] = TileToOverlap(iTile=1, tile_overlap=tile_overlap)

    return tile_to_overlaps_dict


def _CalculateImageFFTs(tiles):
    """
    Ensure all tiles have FFTs calculated and cached
    """
    pool = nornir_pools.GetGlobalLocalMachinePool()

    fft_tasks = []
    for t in tiles.values():
        task = pool.add_task("Create padded image", t.PrecalculateImages)
        task.tile = t  # type: ignore[attr-defined]
        fft_tasks.append(task)

    print("Calculating FFTs\n")
    pool.wait_completion()


def TranslateTiles(transforms, imagepaths, excess_scalar, imageScale=None, max_relax_iterations=None,
                   max_relax_tension_cutoff=None):
    """
    Finds the optimal translation of a set of tiles to construct a larger seemless mosaic.
    :param list transforms: list of transforms for tiles
    :param list imagepaths: list of paths to tile images, must be same length as transforms list
    :param float excess_scalar: How much additional area should we pad the overlapping regions with.
    :param float imageScale: The downsampling of the images in imagepaths.  If None then this is calculated based on the difference in the transform and the image file dimensions
    :param int max_relax_iterations: Maximum number of iterations in the relax stage
    :param float max_relax_tension_cutoff: Stop relaxation stage if the maximum tension vector is below this value
    :return: (offsets_collection, tiles) tuple
    """

    if max_relax_iterations is None:
        max_relax_iterations = 150

    if max_relax_tension_cutoff is None:
        max_relax_tension_cutoff = 1.0

    if imageScale is None:
        imageScale = nornir_imageregistration.tileset.MostCommonScalar(transforms, imagepaths)

    mosaic_tileset = nornir_imageregistration.mosaic_tileset.Create(transforms, imagepaths, imageScale)

    tile_layout = _FindTileOffsets(mosaic_tileset, excess_scalar, image_to_source_space_scale=imageScale)  # type: ignore[arg-type]

    nornir_imageregistration.layout.ScaleOffsetWeightsByPopulationRank(tile_layout)
    nornir_imageregistration.layout.RelaxLayout(tile_layout, max_tension_cutoff=max_relax_tension_cutoff,
                                                max_iter=max_relax_iterations)

    # final_layout = nornir_imageregistration.layout.BuildLayoutWithHighestWeightsFirst(offsets_collection)

    # Create a mosaic file using the tile paths and transforms
    return tile_layout, mosaic_tileset


def TranslateTiles2(tileset: nornir_imageregistration.mosaic_tileset.MosaicTileset,
                    config: nornir_imageregistration.settings.TranslateSettings,
                    report: TranslateReport | None = None):
    """
    Finds the optimal translation of a set of tileset to construct a larger seemless mosaic.
    :param tileset:
    :param config:
    :param report: If given, filled with the tile groups, failed pairs and known offsets used.
        Its join check needs the final tile positions, so ArrangeTilesWithTranslate runs it.
    """

    if report is not None:
        report.tile_count = len(tileset)
        report.image_to_source_space_scale = float(tileset.image_to_source_space_scale)

    if len(tileset) == 1:
        # If there is only one tile then just return it
        single_tile_layout = nornir_imageregistration.layout.Layout()
        single_tile_layout.CreateNode(tileset[0].ID, np.zeros(2))
        if report is not None:
            report.groups = [[int(tileset[0].ID)]]
        return single_tile_layout, tileset

    known_offsets, skipped_known_offsets = _known_offset_links(config.known_offsets, tileset)
    no_overlap_pairs = {offset.ID for offset in known_offsets if offset.IsNoOverlap}
    failed_pairs: dict[tuple[int, int], str] = {}
    translated_groups: list[list[int]] = []

    last_pass_overlaps = None
    translated_layout = None
    iPass = config.max_translate_iterations

    pass_count = 0
    inter_tile_distance_scale_this_pass = config.inter_tile_distance_scale  # first_pass_inter_tile_distance_scale
    # inter_tile_distance_scale_last_pass = inter_tile_distance_scale_this_pass

    # first_pass_overlaps = None #The set of offsets for each tile pair from the first-pass.  Used to align layouts that are not connected.

    stage_reported_overlaps = None
    relaxed_layout = None
    ncc_by_pair: dict[tuple[int, int], float] = {}  # latest masked NCC per pair, across passes
    stage_merge_keys: list[tuple[int, int]] = []  # the stage offsets that joined components on the last pass

    while iPass >= 0:
        result = GenerateTileOverlaps(tileset=tileset,
                                      existing_overlaps=last_pass_overlaps,
                                      offset_epsilon=config.offset_acceptance_threshold,
                                      min_overlap=config.min_overlap,
                                      inter_tile_distance_scale=inter_tile_distance_scale_this_pass,
                                      exclude_diagonal_overlaps=config.exclude_diagonal_overlaps)

        distinct_overlaps = result.generated_overlaps
        new_overlaps = result.new_overlaps
        updated_overlaps = result.updated_overlaps
        removed_overlap_IDs = result.removed_offset_IDs
        non_overlapping_IDs = result.nonoverlapping_tile_IDs

        if stage_reported_overlaps is None:
            # A pair known not to overlap must not join two groups at its stage offset either.
            stage_reported_overlaps = {to.ID: to.offset for to in new_overlaps if to.ID not in no_overlap_pairs}

        new_or_updated_overlaps = list(new_overlaps)
        new_or_updated_overlaps.extend(updated_overlaps)
        # If there is nothing to update we are done
        if len(new_or_updated_overlaps) == 0:
            break

        # If we added or remove tile overlaps then reset loop counter
        # if (len(new_overlaps) > 0 or len(removed_overlap_IDs) > 0) and pass_count < max_passes:
        #    iPass = min_translate_iterations

        # If this is the second pass remove any overlaps from the layout that no longer qualify
        if translated_layout is not None:
            for ID in removed_overlap_IDs:
                translated_layout.RemoveOverlap(ID)  # type: ignore[arg-type]
            # for ID in nonoverlapping_tile_IDs:
            #    if translated_layout.nodes[ID].ConnectedIDs.shape[0] != 0:
            #        raise NornirUserException("Non-overlapping node should not have overlaps")

            # self.assertTrue(translated_layout.nodes[ID].ConnectedIDs.shape[0] == 0, "Non-overlapping node should not have overlaps")
        #                    translated_layout.RemoveNode(ID)

        inter_tile_distance_scale_this_pass = config.inter_tile_distance_scale

        # Create a list of offsets requiring updates
        filtered_overlaps_needing_offsets = []
        if not config.feature_score_calculations_required:
            filtered_overlaps_needing_offsets = new_or_updated_overlaps
        else:
            ScoreTileOverlaps(distinct_overlaps)
            NormalizeOverlapFeatureScores(distinct_overlaps)

            for overlap in new_or_updated_overlaps:
                if config.feature_score_threshold is not None:
                    if (overlap.feature_scores[0] >= config.feature_score_threshold and
                            overlap.feature_scores[1] >= config.feature_score_threshold):
                        filtered_overlaps_needing_offsets.append(overlap)
                    else:
                        if translated_layout is not None:
                            translated_layout.RemoveOverlap(overlap)
                else:
                    filtered_overlaps_needing_offsets.append(overlap)

        translated_layout = _FindTileOffsets(filtered_overlaps_needing_offsets,
                                             excess_scalar=config.excess_scalar,
                                             image_to_source_space_scale=tileset.image_to_source_space_scale,
                                             existing_layout=translated_layout,
                                             use_feature_score=config.use_feature_score,
                                             mask_extrema=config.mask_extrema,
                                             failed_pairs=failed_pairs,
                                             ncc_by_pair=ncc_by_pair)

        scaled_translated_layout = translated_layout.copy()
        # nornir_imageregistration.layout.SetUniformOffsetWeights(scaled_translated_layout)
        nornir_imageregistration.layout.NormalizeOffsetWeights(scaled_translated_layout,
                                                               min_allowed_weight=config.min_offset_weight,
                                                               max_allowed_weight=config.max_offset_weight)

        # Applied after normalization so the measured weights cannot rescale them. Every pass,
        # because each pass rebuilds this copy and may have re-measured the same pair.
        _apply_known_offsets(scaled_translated_layout, known_offsets, tileset)
        # nornir_imageregistration.layout.ScaleOffsetWeightsByPopulationRank(scaled_translated_layout,
        #                                                                    min_allowed_weight=min_offset_weight,
        #                                                                    max_allowed_weight=max_offset_weight)

        #        nornir_imageregistration.layout.NormalizeOffsetWeights(scaled_translated_layout)

        translated_final_layouts = nornir_imageregistration.layout.BuildLayoutWithHighestWeightsFirst(
            scaled_translated_layout)
        translated_final_layouts.extend(
            _unlinked_tile_layouts(tileset, translated_layout, translated_final_layouts))
        # The report's groups, read now: relaxing and merging below move every group into the first layout in place.
        translated_groups = [sorted(int(i) for i in layout.nodes) for layout in translated_final_layouts]

        # Should we do a shorter pass on the first run?
        relax_iterations = config.max_relax_iterations
        # if iPass == min_translate_iterations:
        #     relax_iterations = relax_iterations // 4
        #     if relax_iterations < 10:
        #         relax_iterations = max_relax_iterations // 2

        relaxed_layouts = []
        for layout in translated_final_layouts:
            relaxed_layout = nornir_imageregistration.layout.RelaxLayout(layout,
                                                                         max_iter=relax_iterations,
                                                                         max_tension_cutoff=config.max_relax_tension_cutoff)
            relaxed_layouts.append(relaxed_layout)

        stage_merge_keys = []
        relaxed_layout = nornir_imageregistration.layout.MergeDisconnectedLayoutsWithOffsets(
            relaxed_layouts, stage_reported_overlaps,
            used_offset_keys=stage_merge_keys if report is not None else None)
        if relaxed_layout is None:
            # Merge returns None for an empty layout_list, so an empty translated_final_layouts
            # would have made the three dereferences below fail. Leave the loop and let the
            # stage-position fallback answer instead.
            break

        relaxed_layout.TranslateToZeroOrigin()
        relaxed_layout.UpdateTileTransforms(tileset)
        last_pass_overlaps = distinct_overlaps

        # Copy the relaxed layout positions back into the translated layout
        for ID, node in relaxed_layout.nodes.items():
            if ID not in translated_layout.nodes:
                continue  # a tile that overlaps nothing; its transform above holds its position
            tnode = translated_layout.nodes[ID]
            tnode.Position = node.Position

        iPass -= 1
        pass_count += 1

    # final_layout = nornir_imageregistration.layout.BuildLayoutWithHighestWeightsFirst(offsets_collection)

    if relaxed_layout is None:
        # No pass ever produced a layout, because the very first GenerateTileOverlaps found
        # nothing to align. Reaching the dereference below with None raised
        # "AttributeError: 'NoneType' object has no attribute 'TranslateToZeroOrigin'", which
        # said nothing about the tiles. Two tiles merely touching edge to edge is enough to
        # get here -- adjacency is not overlap -- as are tiles whose stage positions are far
        # apart, or a min_overlap set above what the mosaic actually has (#128).
        #
        # Fall back to the stage positions, matching what the single-tile branch above does
        # with its one node. That is the best available answer when nothing could be measured,
        # and it keeps a disconnected mosaic buildable instead of aborting the section. Tile
        # transforms are deliberately left untouched: no alignment was measured, so there is
        # nothing to write back.
        nornir_shared.prettyoutput.LogErr(
            f"No qualifying tile overlaps found among {len(tileset)} tiles -> Using stage "
            f"coordinates. No alignment could be measured; check that the tiles overlap and "
            f"that min_overlap ({config.min_overlap}) is not above the overlap the mosaic "
            f"actually has.")

        relaxed_layout = nornir_imageregistration.layout.Layout()
        for tile in tileset.values():
            relaxed_layout.CreateNode(tile.ID, tile.FixedBoundingBox.Center)

    if report is not None:
        report.passes = pass_count
        # Each group was assembled from measured or known offsets; groups were joined to one
        # another only by stage offsets. Tiles in no group had no qualifying overlap at all.
        report.groups = translated_groups
        grouped = {tile_id for group in report.groups for tile_id in group}
        report.groups.extend([int(tile_id)] for tile_id in sorted(tileset.keys()) if tile_id not in grouped)
        report.groups.sort(key=lambda group: (-len(group), group[0]))
        report.failed_pairs = [FailedPair(A=int(a), B=int(b), reason=reason)
                               for (a, b), reason in sorted(failed_pairs.items()) if (a, b) not in no_overlap_pairs]
        report.set_known_offsets(known_offsets, skipped_known_offsets)
        report.graph = _final_graph(relaxed_layout, report.groups, known_offsets, ncc_by_pair,
                                    stage_merge_keys, stage_reported_overlaps or {})

    # Create a mosaic file using the tile paths and transforms
    relaxed_layout.TranslateToZeroOrigin()
    return relaxed_layout, tileset


def _unlinked_tile_layouts(tileset: MosaicTileset, translated_layout: Layout,
                           layouts: Sequence[Layout]) -> list[Layout]:
    """A one-tile layout for every tile of *tileset* that is in none of *layouts*.

    BuildLayoutWithHighestWeightsFirst builds layouts from offsets alone, so a tile whose every
    pair was dropped (no match, weight 0, an error) or that overlaps nothing was in no layout, and
    ToMosaicTileset left it out of the mosaic. On RC3-v2 section 1506 (r02) that removed 13 of 881
    tiles without a word. As its own layout, MergeDisconnectedLayoutsWithOffsets places the tile by
    its stage offsets to its neighbours, as it already places every larger block that no measured
    offset reaches. The report lists it as a group of its own and its pairs as failed; the graph
    sidecar lists it as a component with no edges of its own, joined to the rest by its
    ``stage-merge`` rows (or a ``disconnected-merge`` row when it overlaps nothing).

    :param translated_layout: The measured layout; its node positions follow the relaxed layout.
    """
    placed: set[int] = set()
    for layout in layouts:
        placed.update(layout.nodes.keys())

    singles: list[Layout] = []
    for tile_id in sorted(tileset.keys()):
        if tile_id in placed:
            continue
        if translated_layout.Contains(tile_id):
            position = translated_layout.GetPosition(tile_id)
        else:
            position = tileset[tile_id].FixedBoundingBox.Center
        single = Layout()
        single.CreateNode(tile_id, position)
        singles.append(single)
    return singles


class GeneratedTileOverlapsResult(typing.NamedTuple):
    """
    A result object for the GenerateTileOverlaps function
    """
    generated_overlaps: list[TileOverlap]  # All of the overlaps found between tiles
    new_overlaps: list[TileOverlap]  # Overlaps that are new
    updated_overlaps: list[TileOverlap]  # Overlaps that existed previously and were updated
    removed_offset_IDs: set[int]  # Offsets that were removed after the new overlaps were calculated
    nonoverlapping_tile_IDs: set[int]  # Tiles that do not overlap


def GenerateTileOverlaps(tileset: nornir_imageregistration.mosaic_tileset.MosaicTileset,
                         existing_overlaps: list[TileOverlap] | None = None,
                         offset_epsilon: float = 1.0,
                         min_overlap: float | None = None,
                         inter_tile_distance_scale: float | None = None,
                         exclude_diagonal_overlaps: bool = False) \
        -> GeneratedTileOverlapsResult:
    """
    Create a list of TileOverlap objects for each overlapping region in the mosaic.  Assign a feature score to the regions from each image that overlap.
    :param inter_tile_distance_scale:
    :param exclude_diagonal_overlaps:
    :param MosaicTileset tileset: A dictionary of Tile objects or MosaicTileset
    :param existing_overlaps: A list of overlaps created previously.  Scores for these offsets will be copied into the generated offsets if the difference in offset between the tiles
                                   is less than offset_epsilon.
    :param float offset_epsilon: The distance the expected offset between tiles has to change before we recalculate feature scores and registration
    :param float min_overlap: Tiles that overlap less than this amount percentage of area will not be included

    :return: Returns a four-component tuple composed of all found overlaps, the new overlaps, the overlaps that require updating, the deleted overlaps from the existing set, and the IDs of non-overlapping tiles.
             None of the returned overlaps are the same objects as those in the original set
    """
    if not isinstance(tileset, dict):
        raise ValueError(f'tileset parameter is expected to be a dictionary of tiles or a MosaicTileset')

    if inter_tile_distance_scale is None:
        inter_tile_distance_scale = 1.0

    if inter_tile_distance_scale < 0 or inter_tile_distance_scale > 1.0:
        raise ValueError(
            "inter_tile_distance_scale must be in the range 0 to 1: value was {0}".format(inter_tile_distance_scale))

    generated_overlaps = list(nornir_imageregistration.tile_overlap.CreateTileOverlaps(tileset,
                                                                                       tileset.image_to_source_space_scale,
                                                                                       min_overlap=min_overlap,
                                                                                       inter_tile_distance_scale=inter_tile_distance_scale,
                                                                                       exclude_diagonal_overlaps=exclude_diagonal_overlaps))

    removed_offset_IDs = set()
    new_overlaps = []
    updated_overlaps = []
    nonoverlapping_tile_IDs = set(tileset.keys())  # Tiles with no overlaps

    for overlap in generated_overlaps:
        nonoverlapping_tile_IDs -= set(overlap.ID)

    # new_or_updated = []

    # Iterate the current set of overlaps and determine if:
    # 1. The overlap is new and should be included  
    # 2. The overlap is not different in a meaningful way
    # 3. The overlap is changed and should be recalculated
    num_new = 0
    num_different = 0
    num_similiar = 0

    if existing_overlaps is None:
        new_overlaps.extend(generated_overlaps)
        num_new = len(generated_overlaps)
    else:
        existing_dict = {o.ID: o for o in existing_overlaps}
        updated_dict = {o.ID: o for o in generated_overlaps}

        # Remove overlaps that no longer exist so they aren't considered later
        for overlap in existing_overlaps:
            if overlap.ID not in updated_dict:
                #             to_remove = existing_dict[overlap.ID]
                #             del existing_dict[overlap.ID]
                #             existing_overlaps.remove(to_remove)
                print("Removing overlap {0}".format(str(overlap)))
                removed_offset_IDs.add(overlap.ID)

        for updated in generated_overlaps:
            if not updated.ID in existing_dict:
                # new_or_updated.append(updated)
                new_overlaps.append(updated)
                num_new += 1
                print("New overlap {0}".format(str(updated)))
            else:
                existing = existing_dict[updated.ID]

                # Compare the offsets
                delta = updated.scaled_offset - existing.scaled_offset
                distance = nornir_imageregistration.array_distance(delta)

                # Check whether it is significantly different
                if distance < offset_epsilon:
                    # Substantially the same, recycle the feature scores
                    updated.feature_scores = existing.feature_scores
                    num_similiar += 1
                else:
                    updated_overlaps.append(updated)
                    num_different += 1

    print("\n")
    print("Updated Tile Overlaps:")
    print("{0} overlaps new".format(num_new))
    print("{0} overlaps unchanged".format(num_similiar))
    print("{0} overlaps changed".format(num_different))
    print("{0} overlaps removed".format(len(removed_offset_IDs)))
    print("\n")

    return GeneratedTileOverlapsResult(generated_overlaps, new_overlaps, updated_overlaps, removed_offset_IDs,
                                       nonoverlapping_tile_IDs)


def ScoreTileOverlaps(tile_overlaps: Sequence[TileOverlap]):
    """
    Assigns feature scores to TileOverlap objects without scores.
    :param tile_overlaps: list of TileOverlap objects
    :return: The TileOverlap object list
    """

    tile_to_overlaps_dict = CreateTileToOverlapsDict(tile_overlaps)

    tile_feature_score_list = []

    tasks = []
    tile_to_overlaps_keys = list(tile_to_overlaps_dict.keys())

    if len(tile_overlaps) > 1:
        pool = nornir_pools.GetGlobalLocalMachinePool()
    else:
        pool = nornir_pools.GetGlobalSerialPool()

    for tile_ID in tile_to_overlaps_keys:
        tile_overlaps_dict = tile_to_overlaps_dict[tile_ID]

        overlaps = []  # Build a list of overlaps that need to be scored
        for (iTile, tile_overlap) in tile_overlaps_dict.values():
            if tile_overlap.feature_scores[iTile] is None or np.any(np.isnan(np.array(tile_overlap.feature_scores))):
                overlaps.append(TileOverlapDetails(overlap_ID=tile_overlap.ID, iTile=iTile,
                                                   overlapping_rect=tile_overlap.scaled_overlapping_source_rects[
                                                       iTile]))

        if len(overlaps) == 0:
            continue

        first_overlap = list(tile_overlaps_dict.values())[0]
        tile = first_overlap.tile_overlap.Tiles[first_overlap.iTile]
        t = pool.add_task(str(tile_ID), _CalculateTileFeatures, tile.ImagePath, overlaps)
        tasks.append(t)

    for t in tasks:
        tile_feature_scores = t.wait_return()
        #
        #         for score in tile_feature_scores:
        #             filename = os.path.join("C:\Temp", "{0:0.05f}_{1}.tif".format(score.feature_score, score.overlap_ID))
        #             pool.add_task("Save {0}".format(filename), nornir_imageregistration.SaveImage, filename, score.image)

        tile_feature_score_list.extend(tile_feature_scores)

    for score in tile_feature_score_list:
        tile_ID = score.overlap_ID[score.iTile]

        tile_overlaps_dict = tile_to_overlaps_dict[tile_ID]
        specific_overlap = tile_overlaps_dict[score.overlap_ID]

        if tile_ID == specific_overlap.tile_overlap.A.ID:
            specific_overlap.tile_overlap.A_feature_score = score.feature_score
        elif tile_ID == specific_overlap.tile_overlap.B.ID:
            specific_overlap.tile_overlap.B_feature_score = score.feature_score
        else:
            raise ValueError("Tile ID {0} does not match either tile in overlap {1}".format(tile_ID,
                                                                                            specific_overlap.tile_overlap.ID))

    return tile_overlaps


def _CalculateTileFeatures(image_path: str, list_overlap_tuples: list[TileOverlapDetails], feature_coverage_score=None):
    # image = nornir_imageregistration.ImageParamToImageArray(image_path, dtype=np.float32)

    ImageDataList = [TileOverlapFeatureScore(overlap_ID=overlap_ID,
                                             iTile=iTile,
                                             image=None,
                                             # __get_overlapping_image(image, overlapping_rect, excess_scalar=1.0, cval=np.nan),
                                             feature_score=nornir_imageregistration.image_stats.__CalculateFeatureScoreSciPy__(
                                                 __get_overlapping_image(image_path, overlapping_rect,
                                                                         mask_extrema=False,
                                                                         # Do not mask extrema because we are measuring the variance and don't want random numbers injected
                                                                         excess_scalar=1.0, cval=np.nan,
                                                                         dtype=np.float16),  # type: ignore[arg-type]
                                                 feature_coverage_score=feature_coverage_score))
                     for (overlap_ID, iTile, overlapping_rect) in list_overlap_tuples]

    # del image
    return ImageDataList


def _is_scored(score: float | None) -> bool:
    """True if a feature score carries a usable measurement.

    ``TileOverlap`` initializes ``_feature_scores`` to ``(nan, nan)`` and ``ScoreTileOverlaps``
    tests for ``None``, so both mean "not scored yet" rather than "scored as zero".
    """
    return score is not None and bool(np.isfinite(score))


def NormalizeOverlapFeatureScores(tile_overlaps: Iterable[TileOverlap]):
    """
    Adds or updates a normalized_feature_score to all overlaps

    Unscored entries (``None`` or non-finite) are passed through unchanged rather than
    normalized, so they stay distinguishable from a genuine measurement downstream.

    :param tile_overlaps: iterable of TileOverlap objects
    :return: The TileOverlap object list
    """

    # Materialized because both loops below need the same elements. The annotation says
    # Iterable, and a generator silently produced no normalization at all: the first loop
    # exhausted it and the second never ran, leaving every normalized_feature_scores at its
    # previous value. The live caller passes a list, so this was latent. (#123)
    tile_overlaps = list(tile_overlaps)

    # max() over the raw tuples raised TypeError on the None scores ScoreTileOverlaps
    # explicitly allows, because None does not order against float. Reducing over only the
    # scored values also keeps a not-yet-scored (nan) overlap from participating, which
    # previously depended on argument order -- max(0, nan) is 0 but max(nan, 0) is nan. (#123)
    scored = [score for tile_overlap in tile_overlaps
              for score in tile_overlap.feature_scores if _is_scored(score)]
    max_score = max(scored) if len(scored) > 0 else 0.0

    for tile_overlap in tile_overlaps:
        if max_score > 0:
            tile_overlap.normalized_feature_scores = tuple(  # type: ignore[assignment]
                score / max_score if _is_scored(score) else score
                for score in tile_overlap.feature_scores)
        else:
            # Every overlap reported no usable texture, so max_score is 0 and the old division
            # raised ZeroDivisionError. There is no relative information to express here, and
            # normalization only ever supplies a *relative* confidence: relaxation divides
            # weights by their total, so scaling every overlap by the same constant changes
            # nothing. Uniform 1.0 therefore makes this case a no-op. Uniform 0.0 would instead
            # zero every weight, and relaxation's total_weight == 0 branch would then freeze the
            # layout entirely -- a drastic silent outcome for what is only a missing tie-break.
            # Rejecting featureless overlaps stays the job of feature_score_threshold, which
            # compares raw scores and is unaffected by this. (#123)
            tile_overlap.normalized_feature_scores = tuple(  # type: ignore[assignment]
                1.0 if _is_scored(score) else score
                for score in tile_overlap.feature_scores)


# 
# def RefineTranslations(transforms, imagepaths, imageScale=None, subregion_shape=None):
#     '''
#     Refine the initial translate results by registering a number of smaller regions and taking the average offset.  Then update the offsets.
#     This still produces a translation only offset
#     '''
#     if imageScale is None:
#         imageScale = 1.0
#         
#     if subregion_shape is None:
#         subregion_shape = np.array([128, 128])
#         
#     downsample = 1.0 / imageScale
#     
#     tiles = nornir_imageregistration.tile.CreateTiles(transforms, imagepaths)
#     list_tiles = list(tiles.values())
#     pool = nornir_pools.GetGlobalMultithreadingPool()
#     tasks = list()
#     
#     if imageScale is None:
#         imageScale = tileset.MostCommonScalar(transforms, imagepaths)
#     
#     layout = nornir_imageregistration.layout.Layout()    
#     for t in list_tiles:
#         layout.CreateNode(t.ID, t.FixedBoundingBox.Center)
#         
#     for A, B in nornir_imageregistration.tile.IterateOverlappingTiles(list_tiles, minOverlap=0.03):
#         # OK... add some small neighborhoods and register those...
#         (downsampled_overlapping_rect_A, downsampled_overlapping_rect_B, OffsetAdjustment) = nornir_imageregistration.tile.Tile.Calculate_Overlapping_Regions(A, B, imageScale)
# #         
#           
#         task = pool.add_task("Align %d -> %d" % (A.ID, B.ID), __RefineTileAlignmentRemote, A, B, downsampled_overlapping_rect_A, downsampled_overlapping_rect_B, OffsetAdjustment, imageScale, subregion_shape)
#         task.A = A
#         task.B = B
#         task.OffsetAdjustment = OffsetAdjustment
#         tasks.append(task)
# #          
# #         (point_pairs, net_offset) = __RefineTileAlignmentRemote(A, B, downsampled_overlapping_rect_A, downsampled_overlapping_rect_B, OffsetAdjustment, imageScale)
# #         offset = net_offset[0:2] + OffsetAdjustment
# #         weight = net_offset[2]
# #           
# #         print("%d -> %d : %s" % (A.ID, B.ID, str(net_offset)))
# #           
# #         layout.SetOffset(A.ID, B.ID, offset, weight)
#          
#         # print(str(net_offset))
#         
#     for t in tasks:
#         try:
#             (point_pairs, net_offset) = t.wait_return()
#         except Exception as e:
#             print("Could not register %d -> %d" % (t.A.ID, t.B.ID))
#             print("%s" % str(e))
#             continue 
#         
#         offset = net_offset[0:2] + (t.OffsetAdjustment * downsample)
#         weight = net_offset[2]
#         layout.SetOffset(t.A.ID, t.B.ID, offset, weight) 
#         
#         # Figure out what offset we found vs. what offset we expected
#         PredictedOffset = t.B.FixedBoundingBox.Center - t.A.FixedBoundingBox.Center
#         
#         diff = offset - PredictedOffset
#         distance = np.sqrt(np.sum(diff ** 2))
#         
#         print("%d -> %d = %g" % (t.A.ID, t.B.ID, distance))
#         
#     pool.wait_completion()
#     
#     return (layout, tiles)


def _third_is_match(record: nornir_imageregistration.AlignmentRecord | None, match_threshold: float) -> bool:
    """A third is a match when its NCC is at least the section's cut (MATCH_NCC_RATIO x median).

    Not on a clean peak alone, as a whole pair may be: on RC1 0004, thirds with NCC 0.15-0.25 against a
    cut of 0.45 had "clean" peaks 1,800-2,700 px from the other two thirds, on blank resin.
    """
    if record is None:
        return False
    return float(getattr(record, 'masked_ncc', float('nan'))) >= match_threshold


def _end_deviations(thirds: OverlapThirds) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(first - centre, last - centre) offsets, image px, signed so that B is right of (or below) A.

    With A and B swapped the same tissue gives the negated vectors; the sign makes pairs of one axis
    comparable, so the section's typical pattern (lens distortion) can be subtracted (_warp_reference).
    """
    first, centre, last = (np.asarray(r.peak, dtype=np.float64)  # type: ignore[union-attr]
                           for r in (thirds.first, thirds.centre, thirds.last))
    sign = 1.0 if centre[1 - thirds.axis] >= 0 else -1.0
    return (first - centre) * sign, (last - centre) * sign


WarpReference = dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]]
"""Per long axis, the section's typical (first - centre, last - centre) end deviations (_end_deviations)."""


def _warp_reference(thirds: Iterable[OverlapThirds], match_threshold: float) -> WarpReference:
    """The median end deviations of the section's pairs whose three thirds all match, per long axis.

    A camera's lens distortion bends every overlap the same way: on Dominic 2616562 (OneView) the ends of
    every side-by-side pair's overlap differ by a median 50 full-res px, and 91 at most within a capture
    half. Subtracting the section's median leaves what differs between the two captures. An axis with fewer
    than _MIN_WARP_REFERENCE_PAIRS such pairs has no reference (zero).
    """
    deviations: dict[int, list[tuple[NDArray[np.float64], NDArray[np.float64]]]] = {0: [], 1: []}
    for t in thirds:
        if all(_third_is_match(r, match_threshold) for r in (t.first, t.centre, t.last)):
            deviations[t.axis].append(_end_deviations(t))
    reference: WarpReference = {}
    for axis, found in deviations.items():
        if len(found) >= _MIN_WARP_REFERENCE_PAIRS:
            reference[axis] = (np.median([d[0] for d in found], axis=0), np.median([d[1] for d in found], axis=0))
        else:
            reference[axis] = (np.zeros(2), np.zeros(2))
    return reference


def centre_third_warp_px(thirds: OverlapThirds, whole: nornir_imageregistration.AlignmentRecord,
                         image_to_source_space_scale: float, match_threshold: float,
                         reference: WarpReference | None = None) -> float | None:
    """How far apart a pair's end thirds are (full-res px) when its overlap looks warped, else None.

    All three thirds must match (_third_is_match). After removing the section's typical pattern
    (*reference*, _warp_reference), the two end thirds must be displaced from the centre third in opposite
    directions and differ from each other by more than WARP_MIN_END_SHIFT_PX; and the *whole* overlap's
    offset must lie more than WARP_MIN_CENTRE_SHIFT_PX from the centre third's. All in full-res px. There is
    no upper limit here: overlap_is_warped decides which of these are reported as tissue warping.
    """
    records = (thirds.first, thirds.centre, thirds.last)
    if not all(_third_is_match(r, match_threshold) for r in records):
        return None
    opposite, warp_px = _warp_px(thirds, image_to_source_space_scale, reference)
    if not opposite or warp_px <= WARP_MIN_END_SHIFT_PX:
        return None
    off_centre = np.asarray(whole.peak, dtype=np.float64) - np.asarray(thirds.centre.peak, dtype=np.float64)  # type: ignore[union-attr]
    if float(np.linalg.norm(off_centre)) * image_to_source_space_scale <= WARP_MIN_CENTRE_SHIFT_PX:
        return None
    return warp_px


def overlap_is_warped(thirds: OverlapThirds, whole: nornir_imageregistration.AlignmentRecord,
                      image_to_source_space_scale: float, match_threshold: float,
                      reference: WarpReference | None = None) -> bool:
    """True when the tissue in a pair's overlap is warped (centre_third_warp_px) with ends at most
    WARP_MAX_END_SHIFT_PX apart."""
    warp_px = centre_third_warp_px(thirds, whole, image_to_source_space_scale, match_threshold, reference)
    return warp_px is not None and warp_px <= WARP_MAX_END_SHIFT_PX


def _warp_px(thirds: OverlapThirds, image_to_source_space_scale: float,
             reference: WarpReference | None) -> tuple[bool, float]:
    """Whether the ends deviate from the centre in opposite directions, and how far apart they are (full-res px).

    Both after removing the section's typical pattern (*reference*), if given.
    """
    to_first, to_last = _end_deviations(thirds)
    if reference is not None:
        to_first, to_last = to_first - reference[thirds.axis][0], to_last - reference[thirds.axis][1]
    return (float(np.dot(to_first, to_last)) < 0.0,
            float(np.linalg.norm(to_first - to_last)) * image_to_source_space_scale)


def _warped_pair(tile_overlap: TileOverlap, thirds: OverlapThirds, whole: nornir_imageregistration.AlignmentRecord,
                 centre_record: nornir_imageregistration.AlignmentRecord,
                 image_to_source_space_scale: float, reference: WarpReference) -> WarpedPair:
    """The report's record of a warped pair; offsets in full-res px.

    The centre comes from *centre_record*, the full-resolution centre third translate used; the ends, their
    ratios and NCCs from *thirds* (THIRDS_DOWNSAMPLE).
    """
    first, last = (np.asarray(r.peak, dtype=np.float64) * image_to_source_space_scale  # type: ignore[union-attr]
                   for r in (thirds.first, thirds.last))
    centre = np.asarray(centre_record.peak, dtype=np.float64) * image_to_source_space_scale
    whole_peak = np.asarray(whole.peak, dtype=np.float64) * image_to_source_space_scale

    def ratio(record: nornir_imageregistration.AlignmentRecord | None) -> float:
        return float(record.peak_ratio) if record is not None and record.peak_ratio is not None else float('nan')

    def ncc(record: nornir_imageregistration.AlignmentRecord | None) -> float:
        return float(getattr(record, 'masked_ncc', float('nan')))

    return WarpedPair(A=int(tile_overlap.A.ID), B=int(tile_overlap.B.ID), long_axis='y' if thirds.axis == 0 else 'x',
                      centre_dy=float(centre[0]), centre_dx=float(centre[1]),
                      first_dy=float(first[0]), first_dx=float(first[1]),
                      last_dy=float(last[0]), last_dx=float(last[1]),
                      whole_dy=float(whole_peak[0]), whole_dx=float(whole_peak[1]),
                      end_shift_px=float(np.linalg.norm(first - last)),
                      warp_px=_warp_px(thirds, image_to_source_space_scale, reference)[1],
                      centre_peak_ratio=ratio(centre_record), first_peak_ratio=ratio(thirds.first),
                      last_peak_ratio=ratio(thirds.last), centre_ncc=ncc(centre_record),
                      first_ncc=ncc(thirds.first), last_ncc=ncc(thirds.last))


def find_warped_pairs(tile_overlaps: Sequence[TileOverlap], excess_scalar: float, downsample: float,
                      mask_extrema: bool = True) -> tuple[list[WarpedPair], int]:
    """The pairs among *tile_overlaps* whose overlap shows the tissue warped between the two captures.

    For the warp spot check (warp_check), not translate. Each pair is measured on its whole overlap, its
    three thirds along the long axis (THIRDS_DOWNSAMPLE) and its centre third at the images' resolution.
    A pair is warped by overlap_is_warped: the centre lines up while the end thirds are off in opposite
    directions, after removing the typical end pattern (lens distortion) of the pairs measured here
    (_warp_reference), with the NCC cut taken from their median as translate takes it (MATCH_NCC_RATIO).

    :param downsample: Full-res px per image px of the tiles.
    :return: The warped pairs, and how many pairs could be measured.
    """
    pool = nornir_pools.GetGlobalMultithreadingPool() if len(tile_overlaps) > 1 else nornir_pools.GetGlobalSerialPool()
    tasks = [(tile_overlap, pool.add_task(
        f"Warp check {tile_overlap.ID[0]} -> {tile_overlap.ID[1]}", __tile_offset_remote,
        tile_overlap.A.ImagePath, tile_overlap.B.ImagePath, tile_overlap.scaled_overlapping_source_rect_A,
        tile_overlap.scaled_overlapping_source_rect_B, tile_overlap.scaled_offset, excess_scalar,
        mask_extrema=mask_extrema, measure_thirds=True)) for tile_overlap in tile_overlaps]
    measured: list[tuple[TileOverlap, nornir_imageregistration.AlignmentRecord, OverlapThirds]] = []
    for tile_overlap, task in tasks:
        try:
            record = task.wait_return()
        except (FloatingPointError, ValueError):
            continue
        thirds = getattr(record, 'overlap_thirds', None)
        if record.weight > 0 and np.isfinite(float(getattr(record, 'masked_ncc', float('nan')))) and thirds is not None:
            measured.append((tile_overlap, record, thirds))
    if not measured:
        return [], 0
    match_threshold = MATCH_NCC_RATIO * float(np.median([float(r.masked_ncc) for _, r, _ in measured]))  # type: ignore[attr-defined]
    reference = _warp_reference((t for _, _, t in measured), match_threshold)
    warped = []
    for tile_overlap, record, thirds in measured:
        centre_record = getattr(record, 'centre_record', None)
        if centre_record is None or not overlap_is_warped(thirds, record, downsample, match_threshold, reference):
            continue
        warped.append(_warped_pair(tile_overlap, thirds, record, centre_record, downsample, reference))
    return warped, len(measured)


def _FindTileOffsets(tile_overlaps: dict[Any, TileOverlap] | Sequence[TileOverlap],
                     excess_scalar: float,
                     image_to_source_space_scale: float | None = None,
                     existing_layout: Layout | None = None,
                     use_feature_score: bool = False,
                     mask_extrema: bool = True,
                     failed_pairs: dict[tuple[int, int], str] | None = None,
                     ncc_by_pair: dict[tuple[int, int], float] | None = None):
    """Populates the OffsetToTile dictionary for tiles
    :param tile_overlaps: List of all tile overlaps or dictionary whose values are tile overlaps
    :param image_to_source_space_scale: downsample level if known.  None causes it to be calculated.
    :param excess_scalar: How much additional area should we pad the overlapping rectangles with.
    :param existing_layout: A layout object to update with the new offsets.  If None a new layout object is created.
    :param use_feature_score: True if the feature score of the overlapping region should be included in the results and factored into the alignment score
    :param failed_pairs: If given, records why each pair could not be measured, keyed by pair ID;
        a pair measured successfully is removed, so across passes it holds the latest outcome.
    :param ncc_by_pair: The latest masked NCC of every pair measured so far in this translate (updated
        here). A pair is kept only if its NCC is at least ``MATCH_NCC_RATIO`` times the median of these
        (the median stands for what a true match looks like on this section), or its peak ratio is at least
        ``MATCH_CLEAN_PEAK_RATIO``. Pass the same dict on every
        pass, so a later pass that re-measures only a few pairs is judged against the whole section.
        It holds the whole overlap's NCC even for a pair placed by its centre window (CENTRE_WINDOW_PX),
        so the cut every pair faces does not move; the pair itself is judged by the NCC of the offset used.
    :return: A layout object describing the optimal adjustment for each tile to align with each neighboring tile
    """

    if image_to_source_space_scale is None:
        image_to_source_space_scale = 1.0

    if image_to_source_space_scale < 1.0:
        raise ValueError(
            "This might be OK... but images are almost always downsampled.  This exception was added to migrate from old code to this class because at that time all scalars were positive.  For example a downsampled by 4 image must have coordinates multiplied by 4 to match the full-res source space of the transform.")

    downsample = image_to_source_space_scale

    # idx = tileset.CreateSpatialMap([t.FixedBoundingBox for t in tiles], tiles)

    CalculationCount = 0

    # _CalculateImageFFTs(tiles)

    # Each pair is a tile decode plus a small FFT, which the CPU handles well, so spread
    # pairs across every core even in a CuPy session. Pool workers always run NumPy
    # (nornir_pools.init_pool_process), so they never open a CUDA context. Running
    # serially under CuPy left srv-45 at ~2% CPU for 7-10 min per RC3 section.
    if len(tile_overlaps) == 1:
        pool = nornir_pools.GetGlobalSerialPool()
    else:
        pool = nornir_pools.GetGlobalMultithreadingPool()

    tasks = list()

    layout = existing_layout if existing_layout is not None else nornir_imageregistration.layout.Layout()

    list_tile_overlaps = tile_overlaps
    if isinstance(tile_overlaps, dict):
        list_tile_overlaps = list(tile_overlaps.values())

    assert (isinstance(list_tile_overlaps, list))

    for t in list_tile_overlaps:
        if not layout.Contains(t.A.ID):
            layout.CreateNode(t.A.ID, t.A.FixedBoundingBox.Center)

        if not layout.Contains(t.B.ID):
            layout.CreateNode(t.B.ID, t.B.FixedBoundingBox.Center)

    print("Starting tile alignment")
    for tile_overlap in list_tile_overlaps:
        t = pool.add_task("Align %d -> %d" % (tile_overlap.ID[0], tile_overlap.ID[1]),
                          __tile_offset_remote,
                          tile_overlap.A.ImagePath,
                          tile_overlap.B.ImagePath,
                          tile_overlap.scaled_overlapping_source_rect_A,
                          tile_overlap.scaled_overlapping_source_rect_B,
                          tile_overlap.scaled_offset,
                          excess_scalar,
                          mask_extrema=mask_extrema, )

        t.tile_overlap = tile_overlap  # type: ignore[attr-defined]
        tasks.append(t)
        CalculationCount += 1

    if ncc_by_pair is None:
        ncc_by_pair = {}
    measured: list[tuple[TileOverlap, nornir_imageregistration.AlignmentRecord]] = []
    for t in tasks:
        tile_overlap = t.tile_overlap

        try:
            offset = t.wait_return()
        except FloatingPointError as e:  # Very rarely the overlapping region is entirely one color and this error is thrown.
            nornir_shared.prettyoutput.LogErr("FloatingPointError: %d -> %d = %s -> Using stage coordinates." % (
                t.tile_overlap.A.ID, t.tile_overlap.B.ID, str(e)))

            # Leave offset as None so the "if offset is not None" block below is skipped and
            # the RemoveOverlap above stands. Both handlers used to build a stage-position
            # AlignmentRecord with weight 0 here, which made that block run and call SetOffset,
            # re-adding the very spring just removed. d73dd60 introduced RemoveOverlap and the
            # None guard together -- the guard has no other way to be satisfied -- so the
            # leftover assignment had defeated the intended behaviour since it was written.
            # A surviving zero-weight spring is not inert: NormalizeOffsetWeights rescales every
            # weight relative to the layout's weight extrema, so one zero drags the minimum to 0
            # and shifts every other offset's weight, and BuildLayoutWithHighestWeightsFirst
            # skips only NaN weights, so the failed pair was still welded into one component
            # instead of being left for the stage-offset merge. Dropping the spring is what
            # makes this branch's "Using stage coordinates" message true: the node becomes its
            # own component and MergeDisconnectedLayoutsWithOffsets places it by stage
            # offset. (#122)
            offset = None
            layout.RemoveOverlap(tile_overlap)
            if failed_pairs is not None:
                failed_pairs[tile_overlap.ID] = f"FloatingPointError: {e}"
        except ValueError as e:
            nornir_shared.prettyoutput.LogErr(
                f"Could not find overlap between:\n\t{t.tile_overlap.A.ImagePath}\n\t{t.tile_overlap.B.ImagePath,}\nConsider using a feature threshold for this section if results are poor.  This message often caused by aligning blank tiles.\n{e}")
            offset = None
            layout.RemoveOverlap(tile_overlap)
            if failed_pairs is not None:
                failed_pairs[tile_overlap.ID] = f"ValueError: {e}"

        if offset is not None:
            measured.append((tile_overlap, offset))
            ncc = float(getattr(offset, 'whole_ncc', getattr(offset, 'masked_ncc', float('nan'))))
            if np.isfinite(ncc):
                ncc_by_pair[tile_overlap.ID] = ncc
            else:
                ncc_by_pair.pop(tile_overlap.ID, None)

    # Masked registration stage 5: a pair is a match only if its NCC is in family with the section's
    # matches. On RC1 section 4 the in-column pairs had NCC 0.67-0.96 (median 0.90) and the seam pairs
    # whose phase peaks pulled a tile column 600-750 px out had 0.12-0.18 (no peak anywhere in the
    # overlap), yet the phase weights were 0.38-0.44 against 0.6-2.2. MATCH_NCC_RATIO says how the cut
    # was set. The median runs over every pair measured so far, so a later pass that re-measures a few
    # pairs (from a layout that may have drifted) is judged against the whole section. Dropping a pair leaves its
    # tiles to their other neighbours, or to the stage offset if they have none (the FloatingPointError
    # branch above explains why no zero-weight spring is kept). Weight-0 records (no valid overlap or a
    # one-value region) are dropped the same way. A pair below the cut whose peak is clean
    # (MATCH_CLEAN_PEAK_RATIO) is kept: low NCC there means little shared texture, not a wrong shift.
    finite_ncc = [v for v in ncc_by_pair.values() if np.isfinite(v)]
    match_threshold = MATCH_NCC_RATIO * float(np.median(finite_ncc)) if finite_ncc else 0.0
    centre_window_count = sum(1 for _, offset in measured if getattr(offset, 'centre_window', False))
    if centre_window_count:
        print(f"{centre_window_count} of {len(measured)} pair(s) scored a higher NCC on the centre window of their "
              f"overlap than on the whole overlap")
    kept_on_clean_peak = 0
    def _unlink(tile_overlap: TileOverlap) -> None:
        """Drop the pair's spring from an earlier pass, if it has one (a new pair has none yet)."""
        a_id, b_id = tile_overlap.A.ID, tile_overlap.B.ID
        if layout.Contains(a_id) and layout.nodes[a_id].ContainsOffset(b_id):
            layout.RemoveOverlap((a_id, b_id))

    def _is_match(record: nornir_imageregistration.AlignmentRecord) -> bool:
        r = float(getattr(record, 'masked_ncc', float('nan')))
        ratio = float(record.peak_ratio) if record.peak_ratio is not None else float('nan')
        return record.weight > 0 and np.isfinite(r) and (r >= match_threshold or ratio >= MATCH_CLEAN_PEAK_RATIO)

    for tile_overlap, offset in measured:
        # The centre window won on r, but its smaller area can flatten the peak: a pair the whole overlap keeps
        # (often by its clean peak, MATCH_CLEAN_PEAK_RATIO) is not dropped for having tried the window.
        whole_record = getattr(offset, 'whole_record', None)
        if whole_record is not None and not _is_match(offset) and _is_match(whole_record):
            offset = whole_record
        ncc = float(getattr(offset, 'masked_ncc', float('nan')))
        if offset.weight <= 0 or not np.isfinite(ncc):
            _unlink(tile_overlap)
            if failed_pairs is not None:
                failed_pairs[tile_overlap.ID] = ("No shift has enough valid overlap, or the overlap region "
                                                 "is a single value on one side (weight 0)")
            continue
        peak_ratio = float(offset.peak_ratio) if offset.peak_ratio is not None else float('nan')
        if ncc < match_threshold:
            if not peak_ratio >= MATCH_CLEAN_PEAK_RATIO:
                _unlink(tile_overlap)
                if failed_pairs is not None:
                    failed_pairs[tile_overlap.ID] = (f"No match: masked NCC {ncc:.3f} is below {MATCH_NCC_RATIO:g} x "
                                                     f"the section median ({match_threshold:.3f}) and the peak ratio "
                                                     f"{peak_ratio:.2f} is below {MATCH_CLEAN_PEAK_RATIO:g}")
                continue
            kept_on_clean_peak += 1
        if failed_pairs is not None:
            failed_pairs.pop(tile_overlap.ID, None)

        # Figure out what offset we found vs. what offset we expected
        # PredictedOffset = tile_overlap.B.FixedBoundingBox.Center - tile_overlap.A.FixedBoundingBox.Center
        ActualOffset = offset.peak * downsample

        # diff = ActualOffset - PredictedOffset
        # distance = np.sqrt(np.sum(diff ** 2))
        feature_scores = tile_overlap.normalized_feature_scores

        final_weight = offset.weight

        if use_feature_score:
            if feature_scores is None:
                # Binding f_score only inside a "scores is not None" test left it
                # unbound on the first such overlap (UnboundLocalError) and, worse,
                # left the *previous* overlap's score bound for every later one,
                # since this is a loop body. That silently scaled one overlap's
                # weight by an unrelated overlap's texture measurement.
                #
                # Reaching here means the caller asked to scale by feature score
                # without computing one. TranslateSettings.feature_score_calculations_required
                # makes ArrangeTilesWithTranslate run ScoreTileOverlaps and
                # NormalizeOverlapFeatureScores whenever use_feature_score is set,
                # so this is a direct-caller contract violation, not a data case.
                raise ValueError(
                    f"use_feature_score is set but overlap {tile_overlap.ID} has no "
                    f"normalized_feature_scores. Call NormalizeOverlapFeatureScores on "
                    f"the overlaps first, or leave use_feature_score off.")

            final_weight *= min(feature_scores)

        # print("%d -> %d = feature score: %.04g align score: %.04g Final Weight: %.04g Dist: %.04g" % (tile_overlap.A.ID, tile_overlap.B.ID, f_score, offset.weight, final_weight, distance))

        layout.SetOffset(tile_overlap.A.ID, tile_overlap.B.ID, ActualOffset, final_weight)

    pool.wait_completion()

    print("Total offset calculations: " + str(CalculationCount))
    if kept_on_clean_peak:
        print(f"Kept {kept_on_clean_peak} pair(s) below the NCC cut ({match_threshold:.3f}) on a clean peak "
              f"(peak ratio >= {MATCH_CLEAN_PEAK_RATIO:g})")

    return layout


def __get_overlapping_image(imageparam,
                            overlapping_rect: nornir_imageregistration.Rectangle | nornir_imageregistration.type_info.RectLike,
                            excess_scalar: float,
                            mask_extrema: bool = False,
                            cval: float | None | str = None,
                            dtype: np.typing.DTypeLike | None = None):
    """
    Crop the tile's image so it contains the specified rectangle
    :param bool mask_extrema: if true, mask large regions of continuous extrema regions and replace with noise
    """

    if cval is None:
        cval = 'random'

    if excess_scalar > 3:
        excess_scalar = 3.0

    Width = overlapping_rect.Width * excess_scalar  # type: ignore[union-attr]
    Height = overlapping_rect.Height * excess_scalar  # type: ignore[union-attr]
    scaled_rect = nornir_imageregistration.Rectangle.CreateFromCenterPointAndArea(overlapping_rect.Center,  # type: ignore[union-attr]
                                                                                  (Height, Width))

    # scaled_rect = nornir_imageregistration.Rectangle.scale_on_center(overlapping_rect, excess_scalar)
    scaled_rect = nornir_imageregistration.Rectangle.SafeRound(scaled_rect)

    if dtype is None:
        image = nornir_imageregistration.ImageParamToImageArray(imageparam)
        dtype = image.dtype
    else:
        image = nornir_imageregistration.ImageParamToImageArray(imageparam, dtype=dtype)

    # Checked here, not on entry, and only for numeric cval.
    #
    # On entry this read `not np.issubdtype(dtype, np.floating) and np.isnan(cval)`, which had
    # two problems. np.isnan raises TypeError on the 'random' default, so any non-floating
    # dtype crashed before doing any work rather than filling with noise. And it ran before
    # the block above, so with the documented dtype=None it tested np.dtype(None) -- float64 --
    # and passed, even when the image it went on to load was uint16. It was simultaneously too
    # eager to reject and unable to catch the case it existed for (#127).
    if not isinstance(cval, str) and np.isnan(cval) \
            and not np.issubdtype(dtype, np.floating):
        raise ValueError(
            f"Cannot set cval to np.nan for non floating point dtype {np.dtype(dtype)}")

    # This is inefficient because we mask the entire image even though we only need a specific fragment.
    # However it is a pain right now to figure out how much more of the image is going to be grabbed by an expanded bounding
    # box, load that in, mask it, and then expand the boundaries a second time for the remaining area.
    # masked_fraction = 0
    if mask_extrema:
        extremaMask = nornir_imageregistration.CreateExtremaMask(image, size_cutoff=0.01)

    cropped = nornir_imageregistration.CropImage(image,
                                                 Xo=int(scaled_rect.BottomLeft[1]),
                                                 Yo=int(scaled_rect.BottomLeft[0]),
                                                 Width=int(scaled_rect.Width),
                                                 Height=int(scaled_rect.Height),
                                                 cval=cval)

    if mask_extrema:
        extremaMask_cropped = nornir_imageregistration.CropImage(extremaMask,
                                                                 Xo=int(scaled_rect.BottomLeft[1]),
                                                                 Yo=int(scaled_rect.BottomLeft[0]),
                                                                 Width=int(scaled_rect.Width),
                                                                 Height=int(scaled_rect.Height),
                                                                 cval=False)

        cropped = nornir_imageregistration.RandomNoiseMask(cropped, extremaMask_cropped, Copy=False)  # type: ignore[arg-type]

        return cropped, extremaMask_cropped
    else:
        return cropped

    # return nornir_imageregistration.pad_image_for_phase_correlation(cropped, MinOverlap=1.0, PowerOfTwo=True)


class _OverlapRegion(typing.NamedTuple):
    """One tile's side of an overlap: its in-tile pixels, their validity, and where they sit in the full window."""
    image: NDArray
    valid: NDArray[np.bool_]
    window_shape: tuple[int, int]  # the overlap grown by excess_scalar, before trimming to the tile
    centre_shift: NDArray[np.floating]  # (y, x) of the trimmed region's centre minus the window's centre


def _overlap_region_with_validity(image: NDArray, overlapping_rect, excess_scalar: float,
                                  mask_extrema: bool) -> _OverlapRegion:
    """The tile's pixels inside *overlapping_rect* grown by *excess_scalar* (at most 3), with a validity mask.

    The grown window reaches past the tile; those pixels would be invalid (they used to be noise), so the
    region is trimmed to the part inside the tile. Masked NCC ignores invalid pixels and the band-pass pads
    with zeros, so trimming changes nothing but the FFT size (RC1 section 3 vertical pairs: a 3000 x 540
    window around a 1020 px wide tile). With *mask_extrema*, large extrema regions are invalid too.
    Accepts NumPy or CuPy; ops follow ``cp.get_array_module`` (pool workers run NumPy, but a single
    pair runs in-process on the session's backend).
    """
    excess_scalar = min(float(excess_scalar), 3.0)
    window = nornir_imageregistration.Rectangle.SafeRound(
        nornir_imageregistration.Rectangle.CreateFromCenterPointAndArea(
            overlapping_rect.Center, (overlapping_rect.Height * excess_scalar, overlapping_rect.Width * excess_scalar)))
    yo, xo = int(window.BottomLeft[0]), int(window.BottomLeft[1])
    height, width = int(window.Height), int(window.Width)
    y0, x0 = max(yo, 0), max(xo, 0)
    y1, x1 = min(yo + height, int(image.shape[0])), min(xo + width, int(image.shape[1]))
    if y1 <= y0 or x1 <= x0:  # the window misses the tile
        y1, x1 = y0, x0
    region = image[y0:y1, x0:x1].astype(np.float32, copy=True)
    xp = cp.get_array_module(region)
    if mask_extrema and region.size:
        valid = xp.asarray(nornir_imageregistration.CreateExtremaMask(image, size_cutoff=0.01)[y0:y1, x0:x1],
                           dtype=bool)
    else:
        valid = xp.ones(region.shape, dtype=bool)
    region[~valid] = 0
    centre_shift = (np.array((y0 - yo, x0 - xo), dtype=np.float64)
                    + (np.array((y1 - y0, x1 - x0), dtype=np.float64) - np.array((height, width))) / 2.0)
    return _OverlapRegion(region, valid, (height, width), centre_shift)


def __tile_offset_remote(A_Filename: str, B_Filename: str,
                         scaled_overlapping_source_rect_A: nornir_imageregistration.type_info.RectLike,
                         scaled_overlapping_source_rect_B,
                         OffsetAdjustment, excess_scalar,
                         mask_extrema: bool = True,
                         measure_thirds: bool = False) -> nornir_imageregistration.AlignmentRecord:
    """Offset between two tiles by band-pass + masked NCC over their overlapping regions.

    :param A_Filename: Path to tile A
    :param B_Filename: Path to tile B
    :param scaled_overlapping_source_rect_A: Region of overlap on tile A with tile B
    :param scaled_overlapping_source_rect_B: Region of overlap on tile B with tile A
    :param OffsetAdjustment: scaled_offset to account for the (center) position of tile B relative to tile A.  If the overlapping rectangles are perfectly aligned the reported offset would be (0,0).  OffsetAdjustment would be added to that (0,0) result to ensure Tile B remained in the same position.
    :param float excess_scalar: How much additional area should we pad the overlapping rectangles with.
    :param mask_extrema: If true, large regions of continuous extrema take no part in the correlation
    :param measure_thirds: For the warp spot check (warp_check): return the whole overlap's record with
        ``overlap_thirds`` (_measure_overlap_thirds) and ``centre_record``, the centre third measured at
        the images' resolution, attached, and no centre window.
    :return: The record's peak is B's offset from A; ``weight`` is the significance ``atanh(r) * sqrt(n)``
        of the masked NCC peak (0 when no shift has enough valid overlap or either region is flat), and
        ``masked_ncc`` holds the peak NCC r (NaN when there is none). Unless *measure_thirds*: when A's
        overlap is at least CENTRE_WINDOW_PX long, the CENTRE_WINDOW_PX window at its centre is measured
        too, and its record is returned instead (``centre_window`` True, ``whole_record`` the whole
        overlap's) if its NCC r is higher; ``whole_ncc`` holds the whole overlap's r either way.

    Masked registration stage 5: the regions used to be noise-filled outside the tile and over extrema,
    phase-correlated, and weighted by peak/mean times the valid fraction. On RC1 section 4 that gave
    weak, wrong peaks the same weight as real ones (seam pairs 159-166..165-172: weight 0.38-0.44 vs
    0.6-2.2, and five in-column pairs 400-2400 px off at the same weight). See _FindTileOffsets for how
    the NCC decides whether a pair is a match at all.
    """
    min_overlap = 0.25  # of the stage-predicted overlap's area, as the phase correlation's MinOverlap
    dtype = nornir_imageregistration.default_image_dtype()
    A = nornir_imageregistration.LoadImage(A_Filename, dtype=dtype)
    B = nornir_imageregistration.LoadImage(B_Filename, dtype=dtype)
    side_a = _overlap_region_with_validity(A, scaled_overlapping_source_rect_A, excess_scalar, mask_extrema)
    side_b = _overlap_region_with_validity(B, scaled_overlapping_source_rect_B, excess_scalar, mask_extrema)
    del A, B

    valid_pixels = min(int(side_a.valid.sum()), int(side_b.valid.sum()))
    if valid_pixels == 0:
        return _unmeasured_record(OffsetAdjustment)
    rect_area = float(scaled_overlapping_source_rect_A.Width * scaled_overlapping_source_rect_A.Height)  # type: ignore[union-attr]
    min_overlap_fraction = min(1.0, min_overlap * rect_area / valid_pixels)
    # masked_find_offset_at_maximum, in steps, so the thirds below reuse the band-passed regions.
    masked = nornir_imageregistration.masked_correlation
    sigmas = masked.default_bandpass_sigmas(side_a.window_shape)
    f, f_valid = masked.masked_bandpass(side_a.image, side_a.valid, *sigmas)
    g, g_valid = masked.masked_bandpass(side_b.image, side_b.valid, *sigmas)
    to_window = (side_a.centre_shift, side_b.centre_shift, OffsetAdjustment)
    long_axis = 0 if scaled_overlapping_source_rect_A.Height >= scaled_overlapping_source_rect_A.Width else 1  # type: ignore[union-attr]
    ncc, overlap = masked.masked_ncc_surface(f, f_valid, g, g_valid, min_overlap_fraction)
    result = masked.offset_at_maximum(ncc, overlap, side_a.image.shape, side_b.image.shape)
    del ncc, overlap
    if not np.isfinite(result.ncc) or result.record.weight <= 0:
        return _unmeasured_record(OffsetAdjustment)

    record = _offset_record(result, to_window)
    record.whole_ncc = record.masked_ncc  # type: ignore[attr-defined]
    length = int(f.shape[long_axis])
    if measure_thirds:
        record.overlap_thirds = _measure_overlap_thirds(  # type: ignore[attr-defined]
            f, f_valid, g, g_valid, long_axis, min_overlap * rect_area, to_window)
        record.centre_record = _measure_overlap_parts(  # type: ignore[attr-defined]
            f, f_valid, g, g_valid, long_axis, [_third_bounds(length)[1]], min_overlap * rect_area / 3.0,
            to_window, 1)[0]
        return record
    if length >= CENTRE_WINDOW_PX:
        lo = (length - CENTRE_WINDOW_PX) // 2
        centre = _measure_overlap_parts(f, f_valid, g, g_valid, long_axis, [(lo, lo + CENTRE_WINDOW_PX)],
                                        min_overlap * rect_area * CENTRE_WINDOW_PX / length, to_window, 1)[0]
        if centre is not None and float(centre.masked_ncc) > float(record.masked_ncc):  # type: ignore[attr-defined]
            centre.whole_ncc = record.masked_ncc  # type: ignore[attr-defined]
            centre.whole_record = record  # type: ignore[attr-defined]
            centre.centre_window = True  # type: ignore[attr-defined]
            return centre
    return record


def _offset_record(result: nornir_imageregistration.masked_correlation.MaskedOffsetResult,
                   to_window: tuple[NDArray[np.floating], NDArray[np.floating], Any]) -> nornir_imageregistration.AlignmentRecord:
    """A translate record from a masked NCC result; weight = significance.

    The result's peak is centre to centre of the trimmed regions; *to_window* (A's and B's centre_shift,
    and the stage offset adjustment) moves it back to the untrimmed windows' centres and adds the stage offset.
    """
    shift_a, shift_b, offset_adjustment = to_window
    peak = np.asarray(result.record.peak, dtype=np.float64) + shift_a - shift_b
    significance = math.atanh(min(max(result.ncc, -0.999999), 0.999999)) * math.sqrt(max(result.overlap, 0))
    record = nornir_imageregistration.AlignmentRecord(peak + offset_adjustment, max(significance, 0.0),
                                                      peak_ratio=result.record.peak_ratio)
    record.masked_ncc = float(result.ncc)  # type: ignore[attr-defined]
    return record


def _third_bounds(length: int) -> list[tuple[int, int]]:
    """[lo, hi) of the first, centre and last third of *length* px."""
    bounds = [0, round(length / 3.0), round(2.0 * length / 3.0), length]
    return list(itertools.pairwise(bounds))


def _block_reduce(image: NDArray, valid: NDArray[np.bool_], factor: int) -> tuple[NDArray, NDArray[np.bool_], NDArray]:
    """Mean of *image*'s valid pixels in *factor* x *factor* blocks; a block is valid when half its pixels are.

    Rows and columns past a whole block are dropped. Returns the reduced image, its validity, and the
    reduced image's centre minus the original's (original px, (y, x)). Accepts NumPy or CuPy; ops follow
    ``cp.get_array_module``.
    """
    xp = cp.get_array_module(image)
    height, width = (int(image.shape[0]) // factor) * factor, (int(image.shape[1]) // factor) * factor
    blocks = (height // factor, factor, width // factor, factor)
    count = valid[:height, :width].reshape(blocks).sum(axis=(1, 3))
    total = xp.where(valid, image, 0.0)[:height, :width].reshape(blocks).sum(axis=(1, 3))
    reduced_valid = count * 2 >= factor * factor
    reduced = xp.where(reduced_valid, total / xp.maximum(count, 1), 0.0).astype(image.dtype, copy=False)
    centre_shift = (np.array((height, width), dtype=np.float64) - np.asarray(image.shape[:2], dtype=np.float64)) / 2.0
    return reduced, reduced_valid, centre_shift


def _measure_overlap_parts(f: NDArray, f_valid: NDArray[np.bool_], g: NDArray, g_valid: NDArray[np.bool_],
                           axis: int, parts: Sequence[tuple[int, int]] | None, min_overlap_area: float,
                           to_window: tuple[NDArray[np.floating], NDArray[np.floating], Any],
                           factor: int) -> list[nornir_imageregistration.AlignmentRecord | None]:
    """Offsets of parts of A's band-passed overlap region against B's region.

    *parts* are [lo, hi) bands of A's region along *axis*, in px of the region after block-averaging; None
    means its first, centre and last third. B's region is searched whole, so a part finds its match anywhere
    B's region covers. Both regions are first block-averaged by *factor* (1: full resolution). Each shift
    must overlap at least *min_overlap_area* valid pixels (unreduced image px) for a window or a third of it
    for a third: the caller scales the whole-region rule to its part. Records are as translate keeps them
    (_offset_record), in image px; None for a part with no valid shift.
    """
    shift_a = shift_b = np.zeros(2, dtype=np.float64)
    if factor > 1:
        f, f_valid, shift_a = _block_reduce(f, f_valid, factor)
        g, g_valid, shift_b = _block_reduce(g, g_valid, factor)
    if parts is None:
        parts = _third_bounds(int(f.shape[axis]))
        min_overlap_area /= 3.0
    valid_b = int(g_valid.sum())
    fractions = []
    for lo, hi in parts:
        index = [slice(None), slice(None)]
        index[axis] = slice(lo, hi)
        valid = min(int(f_valid[tuple(index)].sum()), valid_b)
        fractions.append(min(1.0, min_overlap_area / (factor * factor) / valid) if valid > 0 else 1.0)
    results = nornir_imageregistration.masked_correlation.masked_find_part_offsets_at_maximum(
        f, f_valid, g, g_valid, parts, axis, fractions)
    records: list[nornir_imageregistration.AlignmentRecord | None] = []
    for r in results:
        if not np.isfinite(r.ncc) or r.record.weight <= 0:
            records.append(None)
            continue
        # Back to the unreduced regions' centres: scale, then undo the dropped edge rows and columns.
        peak = np.asarray(r.record.peak, dtype=np.float64) * factor + shift_a - shift_b
        result = r._replace(record=nornir_imageregistration.AlignmentRecord(peak, r.record.weight,
                                                                            peak_ratio=r.record.peak_ratio))
        records.append(_offset_record(result, to_window))
    return records


def _measure_overlap_thirds(f: NDArray, f_valid: NDArray[np.bool_], g: NDArray, g_valid: NDArray[np.bool_],
                            axis: int, min_overlap_area: float,
                            to_window: tuple[NDArray[np.floating], NDArray[np.floating], Any]) -> OverlapThirds | None:
    """The first, centre and last third's offsets at THIRDS_DOWNSAMPLE (see _measure_overlap_parts).

    Measured at reduced resolution to keep the cost down: they only decide whether a pair is warped; a
    warped pair's centre third is then measured again at full resolution. None when the region is too
    short to split.
    """
    if int(f.shape[axis]) < 3 * _MIN_THIRD_LENGTH * THIRDS_DOWNSAMPLE:
        return None
    records = _measure_overlap_parts(f, f_valid, g, g_valid, axis, None, min_overlap_area, to_window,
                                     THIRDS_DOWNSAMPLE)
    return OverlapThirds(axis, records[0], records[1], records[2])


def _unmeasured_record(offset_adjustment) -> nornir_imageregistration.AlignmentRecord:
    """Weight 0 at the stage offset: the regions had no valid overlap, or one was a single value."""
    record = nornir_imageregistration.AlignmentRecord(peak=offset_adjustment, weight=0)
    record.masked_ncc = float('nan')  # type: ignore[attr-defined]
    return record


def ScoreMosaicQuality(mosaicTileset):
    """
    Walk each overlapping region between tiles.  Subtract the
    """

    list_tiles = list(mosaicTileset.values())
    total_score = 0
    total_pixels = 0

    if len(mosaicTileset) <= 2:
        # This is a special case for tests to simplify debugging when there is only one pair of overlapping images
        for tile_overlap in nornir_imageregistration.tile_overlap.IterateTileOverlaps(list_tiles,
                                                                                      image_to_source_space_scale=mosaicTileset.image_to_source_space_scale):
            score = __AlignmentScoreRemote(tile_overlap.A.ImagePath,
                                           tile_overlap.B.ImagePath,
                                           tile_overlap.scaled_overlapping_source_rect_A,
                                           tile_overlap.scaled_overlapping_source_rect_B)

            return score

    else:

        pool = nornir_pools.GetGlobalMultithreadingPool()
        # pool = nornir_pools.GetGlobalSerialPool()
        tasks = list()

        for tile_overlap in nornir_imageregistration.tile_overlap.IterateTileOverlaps(list_tiles,
                                                                                      image_to_source_space_scale=mosaicTileset.image_to_source_space_scale):
            # (downsampled_overlapping_rect_A, downsampled_overlapping_rect_B, OffsetAdjustment) = nornir_imageregistration.tile.Tile.Calculate_Overlapping_Regions(tile_overlap.A, tile_overlap.B, imageScale)

            # __AlignmentScoreRemote(A.ImagePath, B.ImagePath, downsampled_overlapping_rect_A, downsampled_overlapping_rect_B)

            t = pool.add_task("Score %d -> %d" % (tile_overlap.ID[0], tile_overlap.ID[1]),
                              __AlignmentScoreRemote,
                              tile_overlap.A.ImagePath,
                              tile_overlap.B.ImagePath,
                              tile_overlap.scaled_overlapping_source_rect_A,
                              tile_overlap.scaled_overlapping_source_rect_B)
            tasks.append(t)

        #         OverlappingRegionA = __get_overlapping_image(A.Image, downsampled_overlapping_rect_A, excess_scalar=1.0)
        #         OverlappingRegionB = __get_overlapping_image(B.Image, downsampled_overlapping_rect_B, excess_scalar=1.0)
        #
        #         OverlappingRegionA -= OverlappingRegionB
        #         absoluteDiff = np.fabs(OverlappingRegionA)
        #         score = np.sum(absoluteDiff.flat)

        pool.wait_completion()

        for t in tasks:
            # (score, num_pixels) = t.wait_return()
            score = t.wait_return()
            total_score += score
            # total_pixels += np.prod(num_pixels)

        # return total_score / total_pixels
        return total_score / len(tasks)


def __AlignmentScoreRemote(A_Filename, B_Filename, scaled_overlapping_source_rect_A, scaled_overlapping_source_rect_B,
                           mask_extrema=True):
    """Returns the difference between the images.

    Accepts NumPy or CuPy crops from ``CropImage``; ops follow ``cp.get_array_module``.
    Host-only: file I/O via ``ImageParamToImageArray`` of filenames.
    """

    dtype = nornir_imageregistration.default_image_dtype()
    OverlappingRegionA = None
    OverlappingRegionB = None
    try:
        OverlappingRegionA, extrema_mask_OverlappingRegionA = __get_overlapping_image(  # type: ignore[assignment]
            nornir_imageregistration.ImageParamToImageArray(A_Filename,
                                                            dtype=nornir_imageregistration.default_image_dtype()),
            scaled_overlapping_source_rect_A,
            excess_scalar=1.0,
            mask_extrema=mask_extrema,
            dtype=dtype)  # type: ignore[arg-type]
        OverlappingRegionB, extrema_mask_OverlappingRegionB = __get_overlapping_image(  # type: ignore[assignment]
            nornir_imageregistration.ImageParamToImageArray(B_Filename,
                                                            dtype=nornir_imageregistration.default_image_dtype()),
            scaled_overlapping_source_rect_B,
            excess_scalar=1.0,
            mask_extrema=mask_extrema,
            dtype=dtype)  # type: ignore[arg-type]

        xp = cp.get_array_module(OverlappingRegionA)

        # If the entire region is a solid color, then return the maximum score possible
        if (OverlappingRegionA.min() == OverlappingRegionA.max()) or \
                (OverlappingRegionA.max() == 0) or \
                (OverlappingRegionB.min() == OverlappingRegionB.max()) or \
                (OverlappingRegionB.max() == 0):
            return np.finfo(dtype).max  # type: ignore[call-overload]

        OverlappingRegionA -= OverlappingRegionA.min()
        OverlappingRegionA /= OverlappingRegionA.max()

        OverlappingRegionB -= OverlappingRegionB.min()
        OverlappingRegionB /= OverlappingRegionB.max()

        extremaMask = xp.logical_and(extrema_mask_OverlappingRegionA, extrema_mask_OverlappingRegionB)  # type: ignore[arg-type]

        # ignore_indices = OverlappingRegionA == OverlappingRegionA.max()
        # ignore_indices |= OverlappingRegionA == OverlappingRegionA.min()
        # ignore_indices |= OverlappingRegionB == OverlappingRegionB.max()
        # ignore_indices |= OverlappingRegionB == OverlappingRegionB.min()

        # There was data in the aligned images, but not overlapping.  So we return the maximum value
        any_valid = xp.any(extremaMask)
        if hasattr(any_valid, 'get'):
            any_valid = any_valid.get()
        if not bool(any_valid):
            if np.issubdtype(OverlappingRegionA.dtype, np.integer):
                return np.iinfo(OverlappingRegionA.dtype).max
            else:
                return np.finfo(OverlappingRegionA.dtype).max

        valid_indices = extremaMask

        OverlappingRegionA -= OverlappingRegionB
        absoluteDiff = xp.abs(OverlappingRegionA)

        # Multiple diff by the largest masked area to compensate for the large blank area
        valid_mask_fraction_A = float(nornir_imageregistration.EnsureNumpyArray(
            extrema_mask_OverlappingRegionA.sum())) / (  # type: ignore[union-attr]
                extrema_mask_OverlappingRegionA.shape[0] * extrema_mask_OverlappingRegionA.shape[1])  # type: ignore[union-attr]
        valid_mask_fraction_B = float(nornir_imageregistration.EnsureNumpyArray(
            extrema_mask_OverlappingRegionB.sum())) / (  # type: ignore[union-attr]
                extrema_mask_OverlappingRegionB.shape[0] * extrema_mask_OverlappingRegionB.shape[1])  # type: ignore[union-attr]

        valid_mask_fraction = min(valid_mask_fraction_A, valid_mask_fraction_B)

        absoluteDiff *= valid_mask_fraction

        return float(nornir_imageregistration.EnsureNumpyArray(
            xp.mean(absoluteDiff[valid_indices])))
    except FloatingPointError as e:
        print("FloatingPointError: {0} for images\n\t{1}\n\t{2}".format(str(e), A_Filename, B_Filename))
        raise e
    finally:
        del OverlappingRegionA
        del OverlappingRegionB

        # return (np.sum(absoluteDiff[valid_indices].flat), np.sum(valid_indices))


def TranslateFiles(fileDict):
    """Translate Images expects a dictionary of images, their position and size in pixel space.  It moves the images to what it believes their optimal position is for alignment
       and returns a dictionary of the same form.
       Input: dict[ImageFileName] = [x y width height]
       Output: dict[ImageFileName] = [x y width height]"""

    # We do not want to load each image multiple time, and we do not know how many images we will get so we should not load them all at once.
    # Therefore our first action is building a matrix of each image and their overlapping counterparts
    raise NotImplementedError()


if __name__ == '__main__':
    pass
