"""STOS pair quality scores (full-image ZNCC) and folder-local JSON cache."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

import nornir_imageregistration
import nornir_imageregistration.transforms.factory
from nornir_imageregistration.assemble import ParameterToStosTransform, SourceImageToTargetSpace, TransformStos
from nornir_imageregistration.files.stosfile import StosFile
from nornir_imageregistration.grid_subdivision import CenteredGridDivision
from nornir_imageregistration.refine_shared.cell_roles import Role, masked_zncc
from nornir_shared.files import file_mtime_ns, mtimes_equivalent, replace_when_written
from nornir_shared.histogram import Histogram

QUALITY_CACHE_FILENAME: str = 'stos_quality.json'
QUALITY_CACHE_VERSION: int = 1
DEFAULT_MAX_SIDE: int = 2048
DEFAULT_HIST_BINS: int = 50
DEFAULT_HIST_MIN: float = -1.0
DEFAULT_HIST_MAX: float = 1.0
DEFAULT_CELL_SIZE: int = 256
DEFAULT_GRID_SPACING: int = 192
DEFAULT_CELL_MIN_VALID_FRACTION: float = 0.5
DEFAULT_CELL_DELTA_TOLERANCE: float = 1e-4


@dataclass
class PairZnccResult:
    """Result of a full-pair ZNCC score for one ``.stos`` file."""

    pair_zncc: float
    downsample: float
    stos_checksum: str
    stos_mtime_ns: int
    max_side: int
    scored_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True)
class CellZnccRecord:
    """One fixed-lattice cell score in control-image coordinates."""

    grid_row: int
    grid_col: int
    center_y: float
    center_x: float
    valid_pixel_count: int
    total_pixel_count: int
    exclusion_reason: str | None
    zncc: float | None


@dataclass
class CellZnccResult:
    """Fixed-lattice cell scores and finite-score aggregates for one STOS."""

    cells: list[CellZnccRecord]
    finite_count: int
    median_zncc: float | None
    min_zncc: float | None
    max_zncc: float | None
    cell_size: tuple[int, int]
    grid_spacing: tuple[int, int]
    downsample: float
    stos_checksum: str
    scored_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True)
class CellZnccDeltaRecord:
    """Paired candidate-minus-reference score for one stable lattice cell."""

    grid_row: int
    grid_col: int
    center_y: float
    center_x: float
    reference_zncc: float
    candidate_zncc: float
    delta_zncc: float
    classification: str


@dataclass
class CellZnccComparison:
    """Paired cell deltas and aggregate improved/worse/unchanged counts."""

    cells: list[CellZnccDeltaRecord]
    improved_count: int
    worse_count: int
    unchanged_count: int
    excluded_count: int
    delta_median: float | None
    delta_min: float | None
    delta_max: float | None
    delta_p05: float | None
    delta_p95: float | None
    tolerance: float


@dataclass
class QualityCache:
    """Folder-local map of relative ``.stos`` paths to quality entries."""

    version: int = QUALITY_CACHE_VERSION
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)


def quality_cache_path(group_folder: str) -> str:
    """Return the path of ``stos_quality.json`` under *group_folder*."""
    return os.path.join(group_folder, QUALITY_CACHE_FILENAME)


def cache_key_for_stos(group_folder: str, stos_path: str) -> str:
    """Return a forward-slash relative key for *stos_path* under *group_folder*."""
    rel = os.path.relpath(os.path.abspath(stos_path), os.path.abspath(group_folder))
    return rel.replace('\\', '/')


def load_quality_cache(group_folder: str) -> QualityCache:
    """Load ``stos_quality.json`` from *group_folder*, or an empty cache."""
    path = quality_cache_path(group_folder)
    if not os.path.isfile(path):
        return QualityCache()
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return QualityCache()
    if not isinstance(data, dict):
        return QualityCache()
    entries = data.get('entries', {})
    if not isinstance(entries, dict):
        entries = {}
    version = int(data.get('version', QUALITY_CACHE_VERSION))
    return QualityCache(version=version, entries=dict(entries))


def save_quality_cache(group_folder: str, cache: QualityCache) -> str:
    """Write *cache* to ``stos_quality.json`` under *group_folder*."""
    os.makedirs(group_folder, exist_ok=True)
    path = quality_cache_path(group_folder)
    payload = {
        'version': int(cache.version),
        'entries': cache.entries,
    }
    with replace_when_written(path) as tmp_path, open(tmp_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return path


def entry_is_stale(entry: Mapping[str, Any] | None, stos_path: str) -> bool:
    """Return True when *entry* is missing, incomplete, or out of sync with *stos_path*."""
    if entry is None:
        return True
    if not os.path.isfile(stos_path):
        return True
    if entry.get('pair_zncc') is None:
        return True

    stored_checksum = entry.get('stos_checksum')
    if stored_checksum:
        try:
            current = StosFile.LoadChecksum(stos_path)
        except Exception:
            current = None
        if current is None or str(current) != str(stored_checksum):
            return True
        return False

    stored_mtime = entry.get('stos_mtime_ns')
    try:
        current_mtime = file_mtime_ns(stos_path)
    except OSError:
        return True
    if stored_mtime is None:
        return True
    return not mtimes_equivalent(int(stored_mtime), int(current_mtime))


def _to_numpy(image: Any) -> NDArray[np.floating]:
    """Return a host float array for *image* (CuPy-safe)."""
    host = np.asarray(getattr(image, 'get', lambda: image)(), dtype=np.float64)
    return host


def _positive_int_pair(value: int | tuple[int, int], name: str) -> tuple[int, int]:
    """Normalize a scalar or row/column pair and reject non-positive values."""
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(f'{name} must be a scalar or row/column pair')
        pair = (int(value[0]), int(value[1]))
    else:
        pair = (int(value), int(value))
    if pair[0] <= 0 or pair[1] <= 0:
        raise ValueError(f'{name} values must be positive')
    return pair


def _load_optional_mask(path: str | None, shape: tuple[int, ...]) -> NDArray[np.bool_] | None:
    """Load a mask image if *path* exists; otherwise return None."""
    if path is None or not os.path.isfile(path):
        return None
    mask_img = nornir_imageregistration.ImageParamToImageArray(path)
    mask = _to_numpy(mask_img)
    target_shape = (int(shape[0]), int(shape[1]))
    if mask.shape[:2] != target_shape:
        sy = float(target_shape[0]) / float(max(mask.shape[0], 1))
        sx = float(target_shape[1]) / float(max(mask.shape[1], 1))
        mask = _to_numpy(nornir_imageregistration.ResizeImage(mask.astype(np.float64, copy=False), (sy, sx)))
    return np.asarray(mask > 0.5, dtype=bool)


@dataclass
class _WarpedPair:
    """Internal bounded-resolution warp shared by pair and cell scoring."""

    control: NDArray[np.floating]
    warped: NDArray[np.floating]
    valid: NDArray[np.bool_]
    original_control_shape: tuple[int, int]
    scalar: float
    downsample: float
    stos_checksum: str


def _warp_stos_to_control(
        stos_path: str,
        *,
        downsample: float | None,
        max_side: int | None,
) -> _WarpedPair:
    """Load and warp one STOS at a bounded scoring resolution."""
    if not os.path.isfile(stos_path):
        raise FileNotFoundError(stos_path)

    stos = StosFile.Load(stos_path)
    if stos is None or stos.Transform is None:
        raise ValueError(f'Could not load STOS transform: {stos_path}')

    control = _to_numpy(
        nornir_imageregistration.ImageParamToImageArray(
            stos.ControlImageFullPath,
            dtype=nornir_imageregistration.default_image_dtype(),
        )
    )
    mapped = _to_numpy(
        nornir_imageregistration.ImageParamToImageArray(
            stos.MappedImageFullPath,
            dtype=nornir_imageregistration.default_image_dtype(),
        )
    )
    original_control_shape = (int(control.shape[0]), int(control.shape[1]))

    transform = ParameterToStosTransform(stos_path)
    if transform is None:
        raise ValueError(f'Could not parse transform from {stos_path}')

    stos_downsample = float(stos.Downsample) if stos.Downsample is not None else 1.0
    if downsample is not None and float(downsample) > 0.0:
        requested = float(stos_downsample) / float(downsample)
        scalar = min(1.0, requested) if requested > 0.0 else 1.0
    else:
        scalar = 1.0

    max_dim = int(max_side) if max_side is not None and max_side > 0 else 0
    if max_dim > 0:
        longest = float(max(original_control_shape[0], original_control_shape[1], 1))
        clamp = float(max_dim) / longest
        if 0.0 < clamp < 1.0:
            scalar = min(scalar, clamp)

    if 0.0 < scalar < 1.0:
        control = _to_numpy(nornir_imageregistration.ResizeImage(control, scalar))
        mapped = _to_numpy(nornir_imageregistration.ResizeImage(mapped, scalar))
    else:
        scalar = 1.0

    control_mask = _load_optional_mask(stos.ControlMaskFullPath, control.shape)
    mapped_mask = _load_optional_mask(stos.MappedMaskFullPath, mapped.shape)
    scale_fn = getattr(transform, 'Scale', None)
    scaled = False
    if callable(scale_fn) and scalar != 1.0:
        scale_fn(scalar)
        scaled = True

    try:
        area = np.asarray(control.shape[:2], dtype=np.float64)
        warped_result = SourceImageToTargetSpace(
            transform,
            DataToTransform=mapped,
            output_botleft=np.asarray((0.0, 0.0), dtype=np.float64),
            output_area=area,
            extrapolate=True,
            cval=np.nan,
            return_valid_mask=True,
            interpolation_order=1,
        )
        warped, valid_mask = warped_result  # type: ignore[misc]
        warped = _to_numpy(warped)
        valid = np.asarray(getattr(valid_mask, 'get', lambda: valid_mask)(), dtype=bool)

        if mapped_mask is not None:
            warped_mask_result = SourceImageToTargetSpace(
                transform,
                DataToTransform=mapped_mask.astype(np.float64, copy=False),
                output_botleft=np.asarray((0.0, 0.0), dtype=np.float64),
                output_area=area,
                extrapolate=True,
                cval=0.0,
                return_valid_mask=False,
                interpolation_order=0,
            )
            valid &= _to_numpy(warped_mask_result) > 0.5
        if control_mask is not None:
            valid &= control_mask
    finally:
        if scaled and callable(scale_fn):
            scale_fn(1.0 / scalar if scalar != 0.0 else 1.0)

    applied_downsample = float(stos_downsample / scalar) if scalar != 0.0 else float(stos_downsample)
    return _WarpedPair(
        control=control,
        warped=warped,
        valid=valid,
        original_control_shape=original_control_shape,
        scalar=float(scalar),
        downsample=applied_downsample,
        stos_checksum=str(stos.Checksum or ''),
    )


def compute_pair_zncc(
        stos_path: str,
        *,
        downsample: float | None = None,
        max_side: int | None = DEFAULT_MAX_SIDE,
) -> PairZnccResult:
    """Warp mapped→control for *stos_path* and return masked full-pair ZNCC.

    Images are optionally downsampled so the longest side is at most *max_side*
    (default 2048). The transform is temporarily scaled for that downsample and
    restored afterward. Scoring uses NumPy on the host.
    """
    pair = _warp_stos_to_control(stos_path, downsample=downsample, max_side=max_side)
    score = float(masked_zncc(pair.control, pair.warped, mask=pair.valid))

    try:
        mtime_ns = file_mtime_ns(stos_path)
    except OSError:
        mtime_ns = 0

    return PairZnccResult(
        pair_zncc=score,
        downsample=pair.downsample,
        stos_checksum=pair.stos_checksum,
        stos_mtime_ns=int(mtime_ns),
        max_side=int(max_side) if max_side is not None and max_side > 0 else 0,
    )


def score_cell_zncc_arrays(
        control: NDArray,
        warped: NDArray,
        valid_mask: NDArray[np.bool_],
        *,
        original_control_shape: tuple[int, int] | None = None,
        image_scalar: float = 1.0,
        cell_size: int | tuple[int, int] = DEFAULT_CELL_SIZE,
        grid_spacing: int | tuple[int, int] = DEFAULT_GRID_SPACING,
        min_valid_fraction: float = DEFAULT_CELL_MIN_VALID_FRACTION,
) -> list[CellZnccRecord]:
    """Score one fixed control-space lattice from already warped arrays."""
    control_array = np.asarray(control)
    warped_array = np.asarray(warped)
    valid_array = np.asarray(valid_mask, dtype=bool)
    if control_array.shape[:2] != warped_array.shape[:2] or control_array.shape[:2] != valid_array.shape[:2]:
        raise ValueError('control, warped, and valid_mask must have identical first two dimensions')
    if image_scalar <= 0.0:
        raise ValueError('image_scalar must be positive')
    if not 0.0 <= min_valid_fraction <= 1.0:
        raise ValueError('min_valid_fraction must be in [0, 1]')

    original_shape = original_control_shape or (
        int(control_array.shape[0]),
        int(control_array.shape[1]),
    )
    cell_pair = _positive_int_pair(cell_size, 'cell_size')
    spacing_pair = _positive_int_pair(grid_spacing, 'grid_spacing')
    cell_shape = np.asarray(cell_pair, dtype=np.int64)
    spacing = np.asarray(spacing_pair, dtype=np.int64)

    grid = CenteredGridDivision(
        source_shape=original_shape,
        cell_size=cell_shape,
        grid_spacing=spacing,
    )
    scaled_cell_area = max(
        1,
        int(round(float(cell_shape[0]) * image_scalar))
        * int(round(float(cell_shape[1]) * image_scalar)),
    )
    records: list[CellZnccRecord] = []
    for coord, center in zip(grid.coords, grid.SourcePoints):
        coord_pair = np.asarray(coord, dtype=np.int64).reshape(2)
        center_pair = np.asarray(center, dtype=np.float64).reshape(2)
        scaled_center = np.asarray(center, dtype=np.float64) * float(image_scalar)
        scaled_half = np.asarray(cell_shape, dtype=np.float64) * float(image_scalar) * 0.5
        start = np.floor(scaled_center - scaled_half).astype(np.int64)
        stop = np.ceil(scaled_center + scaled_half).astype(np.int64)
        clipped_start = np.maximum(start, 0)
        clipped_stop = np.minimum(stop, np.asarray(control_array.shape[:2], dtype=np.int64))

        if np.any(clipped_stop <= clipped_start):
            valid_count = 0
            score: float | None = None
            reason: str | None = 'outside_image'
        else:
            slices = (
                slice(int(clipped_start[0]), int(clipped_stop[0])),
                slice(int(clipped_start[1]), int(clipped_stop[1])),
            )
            cell_valid = (
                valid_array[slices]
                & np.isfinite(control_array[slices])
                & np.isfinite(warped_array[slices])
            )
            valid_count = int(np.count_nonzero(cell_valid))
            if valid_count < int(np.ceil(float(min_valid_fraction) * scaled_cell_area)):
                score = None
                reason = 'insufficient_valid_pixels'
            else:
                score = float(masked_zncc(
                    control_array[slices],
                    warped_array[slices],
                    mask=cell_valid,
                ))
                reason = None if np.isfinite(score) else 'nonfinite_zncc'
                if reason is not None:
                    score = None

        records.append(CellZnccRecord(
            grid_row=int(coord_pair.item(0)),
            grid_col=int(coord_pair.item(1)),
            center_y=float(center_pair.item(0)),
            center_x=float(center_pair.item(1)),
            valid_pixel_count=valid_count,
            total_pixel_count=scaled_cell_area,
            exclusion_reason=reason,
            zncc=score,
        ))
    return records


def compute_cell_zncc(
        stos_path: str,
        *,
        cell_size: int | tuple[int, int] = DEFAULT_CELL_SIZE,
        grid_spacing: int | tuple[int, int] = DEFAULT_GRID_SPACING,
        min_valid_fraction: float = DEFAULT_CELL_MIN_VALID_FRACTION,
        downsample: float | None = None,
        max_side: int | None = DEFAULT_MAX_SIDE,
) -> CellZnccResult:
    """Warp a STOS once and score every cell on a fixed control-space lattice."""
    pair = _warp_stos_to_control(stos_path, downsample=downsample, max_side=max_side)
    cells = score_cell_zncc_arrays(
        pair.control,
        pair.warped,
        pair.valid,
        original_control_shape=pair.original_control_shape,
        image_scalar=pair.scalar,
        cell_size=cell_size,
        grid_spacing=grid_spacing,
        min_valid_fraction=min_valid_fraction,
    )
    finite = np.asarray(
        [record.zncc for record in cells if record.zncc is not None],
        dtype=np.float64,
    )
    cell_shape = _positive_int_pair(cell_size, 'cell_size')
    spacing = _positive_int_pair(grid_spacing, 'grid_spacing')
    return CellZnccResult(
        cells=cells,
        finite_count=int(finite.size),
        median_zncc=float(np.median(finite)) if finite.size else None,
        min_zncc=float(np.min(finite)) if finite.size else None,
        max_zncc=float(np.max(finite)) if finite.size else None,
        cell_size=cell_shape,
        grid_spacing=spacing,
        downsample=pair.downsample,
        stos_checksum=pair.stos_checksum,
    )


def compare_cell_zncc(
        reference: Sequence[CellZnccRecord],
        candidate: Sequence[CellZnccRecord],
        *,
        tolerance: float = DEFAULT_CELL_DELTA_TOLERANCE,
) -> CellZnccComparison:
    """Join two cell-score sets by grid ID and summarize candidate deltas."""
    reference_by_id = {(cell.grid_row, cell.grid_col): cell for cell in reference}
    candidate_by_id = {(cell.grid_row, cell.grid_col): cell for cell in candidate}
    all_ids = sorted(set(reference_by_id) | set(candidate_by_id))
    deltas: list[CellZnccDeltaRecord] = []
    excluded_count = 0
    for key in all_ids:
        ref = reference_by_id.get(key)
        cand = candidate_by_id.get(key)
        if ref is None or cand is None or ref.zncc is None or cand.zncc is None:
            excluded_count += 1
            continue
        delta = float(cand.zncc - ref.zncc)
        if delta > tolerance:
            classification = 'improved'
        elif delta < -tolerance:
            classification = 'worse'
        else:
            classification = 'unchanged'
        deltas.append(CellZnccDeltaRecord(
            grid_row=key[0],
            grid_col=key[1],
            center_y=ref.center_y,
            center_x=ref.center_x,
            reference_zncc=float(ref.zncc),
            candidate_zncc=float(cand.zncc),
            delta_zncc=delta,
            classification=classification,
        ))

    values = np.asarray([record.delta_zncc for record in deltas], dtype=np.float64)
    return CellZnccComparison(
        cells=deltas,
        improved_count=sum(record.classification == 'improved' for record in deltas),
        worse_count=sum(record.classification == 'worse' for record in deltas),
        unchanged_count=sum(record.classification == 'unchanged' for record in deltas),
        excluded_count=excluded_count,
        delta_median=float(np.median(values)) if values.size else None,
        delta_min=float(np.min(values)) if values.size else None,
        delta_max=float(np.max(values)) if values.size else None,
        delta_p05=float(np.percentile(values, 5)) if values.size else None,
        delta_p95=float(np.percentile(values, 95)) if values.size else None,
        tolerance=float(tolerance),
    )


def pair_result_to_entry(
        result: PairZnccResult,
        *,
        refine: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a :class:`PairZnccResult` into a cache entry dict."""
    entry = asdict(result)
    if refine is not None:
        entry['refine'] = dict(refine)
    return entry


def merge_entry(
        cache: QualityCache,
        key: str,
        *,
        pair: PairZnccResult | None = None,
        refine: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Insert or update cache entry *key*; returns the updated entry."""
    entry = dict(cache.entries.get(key, {}))
    if pair is not None:
        entry.update(asdict(pair))
    if refine is not None:
        existing_refine = entry.get('refine')
        if isinstance(existing_refine, dict):
            merged = dict(existing_refine)
            merged.update(refine)
            entry['refine'] = merged
        else:
            entry['refine'] = dict(refine)
    cache.entries[key] = entry
    return entry


def refine_summary_from_diagnostics(
        npz_path: str,
        *,
        pass_index: int | None = None,
) -> dict[str, Any] | None:
    """Build a refine summary dict from a ``refine_passNN_diagnostics.npz`` file.

    Uses LOCKABLE roles when present; otherwise locked cells. Returns None when
    the file is missing or unreadable.
    """
    if not os.path.isfile(npz_path):
        return None
    try:
        data = np.load(npz_path)
    except (OSError, ValueError):
        return None

    zncc = np.asarray(data['zncc'], dtype=np.float64) if 'zncc' in data.files else None
    locked = np.asarray(data['locked'], dtype=bool) if 'locked' in data.files else None
    role = np.asarray(data['role'], dtype=np.int64) if 'role' in data.files else None

    summary: dict[str, Any] = {}
    if pass_index is not None:
        summary['pass'] = int(pass_index)
    else:
        # Infer pass from filename refine_passNN_diagnostics.npz when possible.
        base = os.path.basename(npz_path)
        if base.startswith('refine_pass') and '_diagnostics' in base:
            try:
                summary['pass'] = int(base[len('refine_pass'):].split('_', 1)[0])
            except ValueError:
                pass

    n = 0
    if locked is not None:
        n = int(locked.size)
        summary['lock_frac'] = float(np.mean(locked)) if n > 0 else 0.0

    scores: NDArray[np.floating] | None = None
    if zncc is not None:
        if role is not None and role.shape == zncc.shape:
            mask = role == int(Role.LOCKABLE)
            scores = zncc[mask & np.isfinite(zncc)]
        if (scores is None or scores.size == 0) and locked is not None and locked.shape == zncc.shape:
            scores = zncc[locked & np.isfinite(zncc)]
        if scores is None or scores.size == 0:
            scores = zncc[np.isfinite(zncc)]
        if scores is not None and scores.size > 0:
            summary['median_lock_zncc'] = float(np.median(scores))

    return summary if summary else None


def find_latest_refine_diagnostics(directory: str) -> tuple[str, int] | None:
    """Return ``(npz_path, pass_index)`` for the highest refine pass under *directory*."""
    if not os.path.isdir(directory):
        return None
    best: tuple[str, int] | None = None
    for name in os.listdir(directory):
        if not (name.startswith('refine_pass') and name.endswith('_diagnostics.npz')):
            continue
        mid = name[len('refine_pass'):].split('_', 1)[0]
        try:
            pass_index = int(mid)
        except ValueError:
            continue
        path = os.path.join(directory, name)
        if best is None or pass_index > best[1]:
            best = (path, pass_index)
    return best


def find_refine_diagnostics_for_stos(group_folder: str, stos_path: str) -> tuple[str, int] | None:
    """Return ``(npz_path, pass_index)`` of the last refine pass for *stos_path*, or None.

    Refine writes each pair's passes under ``<group>/refine_diagnostics/<stos stem>/``.
    Files directly in the group folder name no pair, so they are never attached.
    """
    stos_stem = os.path.splitext(os.path.basename(stos_path))[0]
    return find_latest_refine_diagnostics(os.path.join(group_folder, 'refine_diagnostics', stos_stem))


def score_stos_into_cache(
        group_folder: str,
        stos_path: str,
        *,
        cache: QualityCache | None = None,
        force: bool = False,
        max_side: int | None = DEFAULT_MAX_SIDE,
        downsample: float | None = None,
        refine_diagnostics_dir: str | None = None,
) -> tuple[QualityCache, dict[str, Any], bool]:
    """Ensure *stos_path* has a fresh pair_zncc entry in the group cache.

    Returns ``(cache, entry, computed)`` where *computed* is True when ZNCC ran.
    """
    if cache is None:
        cache = load_quality_cache(group_folder)
    key = cache_key_for_stos(group_folder, stos_path)
    entry = cache.entries.get(key)
    computed = False
    if force or entry_is_stale(entry, stos_path):
        result = compute_pair_zncc(stos_path, downsample=downsample, max_side=max_side)
        entry = merge_entry(cache, key, pair=result)
        computed = True
    else:
        entry = dict(entry or {})

    if refine_diagnostics_dir is not None:
        # The folder's latest npz belongs to whichever pair refined last; use this pair's own.
        found = find_refine_diagnostics_for_stos(refine_diagnostics_dir, stos_path)
        if found is not None:
            npz_path, pass_index = found
            refine = refine_summary_from_diagnostics(npz_path, pass_index=pass_index)
            if refine is not None:
                entry = merge_entry(cache, key, refine=refine)

    return cache, entry, computed


def non_stale_pair_scores(
        group_folder: str,
        stos_paths: Sequence[str],
        *,
        cache: QualityCache | None = None,
) -> list[float]:
    """Return non-stale ``pair_zncc`` values for *stos_paths* under *group_folder*."""
    if cache is None:
        cache = load_quality_cache(group_folder)
    scores: list[float] = []
    for path in stos_paths:
        key = cache_key_for_stos(group_folder, path)
        entry = cache.entries.get(key)
        if entry_is_stale(entry, path):
            continue
        value = entry.get('pair_zncc') if entry is not None else None
        if value is None:
            continue
        try:
            scores.append(float(value))
        except (TypeError, ValueError):
            continue
    return scores


def build_quality_histogram(
        scores: Sequence[float],
        *,
        min_val: float = DEFAULT_HIST_MIN,
        max_val: float = DEFAULT_HIST_MAX,
        num_bins: int = DEFAULT_HIST_BINS,
) -> Histogram:
    """Build an in-memory :class:`Histogram` from *scores* via ``Init`` + ``Add``."""
    hist = Histogram.Init(minVal=float(min_val), maxVal=float(max_val), numBins=int(num_bins))
    if scores:
        hist.Add([float(v) for v in scores])
    return hist


def attach_scores_to_paths(
        group_folder: str,
        path_by_key: Mapping[str, str | None],
        *,
        cache: QualityCache | None = None,
) -> dict[str, float | None]:
    """Map logical keys to non-stale ``pair_zncc`` (or None) for each path."""
    if cache is None:
        cache = load_quality_cache(group_folder)
    out: dict[str, float | None] = {}
    for name, path in path_by_key.items():
        if path is None or not os.path.isfile(path):
            out[name] = None
            continue
        key = cache_key_for_stos(group_folder, path)
        entry = cache.entries.get(key)
        if entry_is_stale(entry, path):
            out[name] = None
            continue
        value = entry.get('pair_zncc') if entry is not None else None
        try:
            out[name] = float(value) if value is not None else None
        except (TypeError, ValueError):
            out[name] = None
    return out


#: Local high-pass sigma (pixels at the scoring downsample) of the Stos-overlay-contrast rule.
CONTRAST_HIGHPASS_SIGMA: float = 25.0
#: Percentiles of the masked tissue the high-passed image is stretched between.
CONTRAST_PERCENTILES: tuple[float, float] = (1.0, 99.0)
#: Fewest pixels inside both masks for which a contrasted NCC is computed; fewer gives NaN.
CONTRASTED_NCC_MIN_PIXELS: int = 100
#: Relative size tolerance between an image and the .stos ImageDim (pyramid rounding, integer shrink).
STOS_SIZE_TOLERANCE: float = 0.01


class StosInputMismatch(ValueError):
    """The images given for a .stos are not the ones it was computed on: control and mapped swapped, or the
    images are at another downsample (or are other mosaics)."""
    swapped: bool
    control_shape: tuple[int, ...]
    mapped_shape: tuple[int, ...]
    want_control: tuple[float, float] | None
    want_mapped: tuple[float, float] | None

    def __init__(self, message: str, *, swapped: bool, control_shape: tuple[int, ...],
                 mapped_shape: tuple[int, ...], want_control: tuple[float, float] | None,
                 want_mapped: tuple[float, float] | None) -> None:
        super().__init__(message)
        self.swapped = swapped
        self.control_shape = control_shape
        self.mapped_shape = mapped_shape
        self.want_control = want_control
        self.want_mapped = want_mapped


@dataclass(frozen=True)
class ContrastedPairScore:
    """Contrasted masked NCC of a .stos pair, with the contrasted images it was computed on."""
    ncc: float
    #: Pixels inside both masks as a fraction of the control mask.
    overlap: float
    control: NDArray[np.floating]
    warped: NDArray[np.floating]


def load_grey_image(path: str, shrink: int = 1) -> NDArray[np.float32]:
    """Greyscale image as float32 (host), reduced by an integer ``shrink`` with bilinear resampling."""
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path).convert("L")
    if shrink > 1:
        im = im.resize((im.width // shrink, im.height // shrink), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def contrast_over_mask(img: NDArray[np.floating], mask: NDArray[np.bool_],
                       sigma: float = CONTRAST_HIGHPASS_SIGMA) -> NDArray[np.floating]:
    """High-pass (image minus a Gaussian), then stretch to 0..1 over the masked tissue only. Host NumPy."""
    hp = img - ndimage.gaussian_filter(img, sigma)
    vals = hp[mask]
    if vals.size == 0:
        return np.zeros_like(hp)
    lo, hi = np.percentile(vals, CONTRAST_PERCENTILES)
    return np.clip((hp - lo) / max(hi - lo, 1e-6), 0, 1)


def _stos_size(dim: list[float] | None) -> tuple[float, float] | None:
    """(width, height) of a .stos ImageDim line (x, y, width, height); None when the file has none."""
    if dim is None or len(dim) != 4 or dim[2] <= 0 or dim[3] <= 0:
        return None
    return float(dim[2]), float(dim[3])


def _size_matches(shape: tuple[int, ...], size: tuple[float, float]) -> bool:
    """True when an image of shape (height, width) is the ImageDim size, within rounding."""
    return all(abs(got - want) <= max(2.0, STOS_SIZE_TOLERANCE * want) for got, want in zip((shape[1], shape[0]), size))


def check_stos_inputs(stos: StosFile, control_path: str, mapped_path: str,
                      control_shape: tuple[int, ...], mapped_shape: tuple[int, ...]) -> None:
    """Raise StosInputMismatch when the images do not fit the .stos: swapped, or not its ImageDim size.

    Swapped is detected by name (the images' file names are the .stos's, in the other order) or by size.
    A .stos without ImageDim lines is not checked for size.
    """
    want_control, want_mapped = _stos_size(stos.ControlImageDim), _stos_size(stos.MappedImageDim)

    def mismatch(swapped: bool) -> StosInputMismatch:
        kind = "control and mapped are swapped" if swapped else "the images are not the size the .stos was computed on"
        return StosInputMismatch(f"{kind}: control {control_shape[1]}x{control_shape[0]}, mapped "
                                 f"{mapped_shape[1]}x{mapped_shape[0]}, .stos {want_control} / {want_mapped}",
                                 swapped=swapped, control_shape=control_shape, mapped_shape=mapped_shape,
                                 want_control=want_control, want_mapped=want_mapped)

    given = (os.path.basename(control_path).lower(), os.path.basename(mapped_path).lower())
    named = ((stos.ControlImageName or "").lower(), (stos.MappedImageName or "").lower())
    if given[0] != given[1] and given == named[::-1]:
        raise mismatch(True)
    if want_control is None or want_mapped is None:
        return
    if _size_matches(control_shape, want_control) and _size_matches(mapped_shape, want_mapped):
        return
    if _size_matches(control_shape, want_mapped) and _size_matches(mapped_shape, want_control):
        raise mismatch(True)
    raise mismatch(False)


def score_stos_contrasted(stos_path: str, control_path: str, control_mask_path: str, mapped_path: str,
                          mapped_mask_path: str, shrink: int = 1) -> ContrastedPairScore:
    """Contrasted masked NCC of control vs mapped warped by ``stos_path`` (Stos-overlay-contrast rule).

    Pass the Leveled (or Quantized) images and their Assemble masks, not Blob, at the .stos's downsample, or
    ``shrink`` times larger (``shrink=2`` scores a ds64 brute on ds32 images). Each image is high-passed and
    stretched over its own masked tissue; the NCC counts only pixels inside both masks, and is NaN with fewer than
    CONTRASTED_NCC_MIN_PIXELS of them. Raises StosInputMismatch when the images do not fit the .stos. Host NumPy.
    """
    stos = StosFile.Load(stos_path)
    transform = nornir_imageregistration.transforms.factory.LoadTransform(stos.Transform, pixelSpacing=1.0)
    ctrl, cmask = load_grey_image(control_path, shrink), load_grey_image(control_mask_path, shrink) > 0
    mapped, mmask = load_grey_image(mapped_path, shrink), load_grey_image(mapped_mask_path, shrink) > 0
    check_stos_inputs(stos, control_path, mapped_path, ctrl.shape, mapped.shape)
    warped = TransformStos(transform, fixedImage=ctrl, warpedImage=mapped)
    warped_mask = TransformStos(transform, fixedImage=ctrl, warpedImage=mmask.astype(np.float32))
    warped = np.asarray(nornir_imageregistration.EnsureNumpyArray(warped), dtype=np.float32)
    wmask = np.asarray(nornir_imageregistration.EnsureNumpyArray(warped_mask)) > 0.5
    both = cmask & wmask & (warped > 0)
    c, w = contrast_over_mask(ctrl, cmask), contrast_over_mask(warped, wmask)
    ncc = float(np.corrcoef(c[both], w[both])[0, 1]) if both.sum() > CONTRASTED_NCC_MIN_PIXELS else float("nan")
    return ContrastedPairScore(ncc=ncc, overlap=float(both.sum() / max(cmask.sum(), 1)), control=c, warped=w)
