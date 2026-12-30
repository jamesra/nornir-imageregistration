"""
Noise-aware quantization ("crushing") of raw TEM tiles.

Shot-noise-limited TEM tiles carry many more intensity levels than their noise
lets anyone distinguish. Crushing stores ``floor((raw - offset) / step)`` with
``step = k * sigma`` counts, where sigma is the detector noise estimated from the
finest Haar wavelet subband. With ``k = 2.5`` a 16-bit tile keeps about 35-40
levels and fits in 8 bits, which cuts PNG size by ~86% against raw uint16.

The step is chosen once per section so every tile in a section shares one
intensity unit; per-tile steps would give neighbouring tiles different units and
break the section histogram, contrast and assembly. The parameters are stored in
each PNG (``tEXt`` chunk ``nornir_crush``) and on the volume's filter node, so the
quantized signal can be mapped back to approximate counts with :func:`uncrush`.

Host-only: tiles are read from and written to files with NumPy and Pillow.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import struct
import zlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import DTypeLike, NDArray
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from nornir_imageregistration import tile_shading
from nornir_imageregistration.io_retry import (
    WRITE_ATTEMPTS,
    WRITE_BASE_DELAY,
    call_with_io_retry,
    write_with_io_retry,
)

CRUSH_VERSION = 1
#: Quantization step in noise sigmas (stored-data parameter: changing it means a rebuild). Chosen 2026-10-30 (ab03843)
#: on three 4080^2 uint16 tiles: k = 2.5 keeps 34-39 levels, added RMS error 0.72 sigma (docs/publication_notes.md).
DEFAULT_CRUSH_K = 2.5
#: Side (px) of the centre crop the noise sigma is measured on; part of the recorded SIGMA_METHOD (stored with every
#: crushed section as CrushSigmaMethod), so it changes only with a new method name (ab03843: ~0.1 s per tile).
SIGMA_CROP_PX = 2048
SIGMA_METHOD = f'haar_hh_mad_center{SIGMA_CROP_PX}'
PNG_TEXT_KEY = 'nornir_crush'
#: Filter attribute of a section whose tiles were divided by their brightness gain before they were quantized.
GAIN_FIRST_ATTRIB = 'CrushGainFirst'
#: Chunk keys of a gain-first tile.  Diagnostic only: nothing downstream corrects the codes with them, because the codes
#: already are gain-corrected counts.  (``gain`` is a different key: TileGains' correction still to be applied.)
IMPORT_GAIN_KEY = 'import_gain'
IMPORT_GAIN_CORRECTED_KEY = 'import_gain_corrected'
#: The tile's own shade field (``tile_shading`` coefficients) it was divided by before the crush. Diagnostic, like the
#: import gain: readers do not apply it.
IMPORT_SHADING_KEY = 'import_shading'
#: Filter attribute: every tile was divided by its own shade field before the crush, so no field is applied on reading.
SHADE_FIRST_ATTRIB = 'CrushShadeFirst'
#: A tile with a solved gain below this has essentially no beam: it is flagged, not amplified (its noise would be).
MIN_CORRECTABLE_GAIN = 0.05
# zlib level for crushed tiles only (uncrushed images keep their own settings).
# Benchmark 2026-11-06: 96 crops of 512x512 crushed 8-bit tiles from RC2-mirror 0943 Raw8 level 1, Pillow PNG encode,
# one thread. Quantized codes are mostly noise, so higher zlib effort buys little size:
#   setting         ms/tile   KB/tile
#   level 1             2       139.2
#   level 3             3        80.1
#   level 6 (old)       9        75.7
#   level 7            19        72.7   <- chosen: within 2% of the best size at a quarter of optimize=True's time
#   level 9            72        72.0
#   optimize=True      74        71.5   (was used for pyramid levels)
# 2026-12-19, build2 CPU-bound (PNG encode 24% of AssembleTiles samples). 40 real quantized 512x512 tiles (RC2-mirror
# 0139 Raw8 level 1), one thread, level 7 at 26.0 ms and 67.2 KB: level 6 17.6 ms (+1%), level 5 9.1 ms (+3%),
# level 4 6.6 ms (+3%), level 3 6.1 ms (+12%). build2 on RC3-v2 tiles: level 4 is the size of level 6 at a third of
# the time. Pixels are identical at every level. James chose level 4 (relayed by Build2: Host, 2026-12-19; q002247).
PNG_COMPRESS_LEVEL = 4

#: How images coarser than level 1 are quantized (James, 2026-12-03). Rule 1: each level has its own 8-bit step and
#: offset from :func:`level_params`, and is shrunk from the level above in counts, not in codes. Recorded as
#: ``CrushLevelRule`` on the TilePyramid and Tileset nodes (VolumeData and VikingXML); each of their ``<Level>``
#: nodes coarser than 1 records its ``CrushStep`` and ``CrushOffset``. Level 1 keeps the section parameters.
LEVEL_RULE = 1
LEVEL_RULE_ATTRIB = 'CrushLevelRule'
#: Pixel fractions of the level-1 code histogram whose counts bound the codes of coarser levels.
LEVEL_RANGE_FRACTIONS = (0.001, 0.999)
#: Coarser levels are always stored in 8 bits.
LEVEL_BITS = 8

# Donoho-Johnstone: MAD / 0.6745 estimates sigma for Gaussian noise.
_MAD_TO_SIGMA = 0.6745


@dataclasses.dataclass(frozen=True)
class CrushParams:
    """Section-wide crush parameters; ``counts ~= q * step + step / 2 + offset``.

    ``step`` and ``offset`` are integers for level 1 (the section's tiles) and floats for the coarser levels of
    :func:`level_params`.
    """
    k: float
    step: int | float
    sigma: float
    offset: int | float
    bits: int
    source_dtype: str
    sigma_method: str = SIGMA_METHOD
    version: int = CRUSH_VERSION

    @property
    def max_code(self) -> int:
        """Largest stored code; larger quotients are clipped to it."""
        return (1 << self.bits) - 1

    @property
    def storage_dtype(self) -> np.dtype:
        return np.dtype(np.uint8) if self.bits <= 8 else np.dtype(np.uint16)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> CrushParams:
        values = json.loads(text)
        return cls(**{f.name: values[f.name] for f in dataclasses.fields(cls) if f.name in values})

    def to_attributes(self) -> dict[str, str]:
        """Attribute strings for a volume metadata node (``Crush*`` names)."""
        return {
            'CrushVersion': str(self.version),
            'CrushK': repr(float(self.k)),
            'CrushStep': str(self.step),
            'CrushSigma': repr(float(self.sigma)),
            'CrushOffset': str(self.offset),
            'CrushBits': str(self.bits),
            'CrushSourceDtype': self.source_dtype,
            'CrushSigmaMethod': self.sigma_method,
        }

    @classmethod
    def from_attributes(cls, attrib: Mapping[str, str]) -> CrushParams | None:
        """Inverse of :meth:`to_attributes`; None when the node was not crushed."""
        if 'CrushStep' not in attrib:
            return None

        return cls(k=float(attrib['CrushK']),
                   step=int(attrib['CrushStep']),
                   sigma=float(attrib['CrushSigma']),
                   offset=int(attrib['CrushOffset']),
                   bits=int(attrib['CrushBits']),
                   source_dtype=attrib['CrushSourceDtype'],
                   sigma_method=attrib.get('CrushSigmaMethod', SIGMA_METHOD),
                   version=int(attrib.get('CrushVersion', CRUSH_VERSION)))

    def same_quantization(self, other: CrushParams | None) -> bool:
        """True when *other* produces identical tiles (sigma itself may differ in its last digits)."""
        return other is not None and \
            (self.version, self.step, self.offset, self.bits) == (other.version, other.step, other.offset, other.bits)


def _center_crop(image: NDArray, crop: int) -> NDArray:
    """Even-aligned center crop of at most ``crop`` pixels per axis."""
    h = min(image.shape[0], crop) // 2 * 2
    w = min(image.shape[1], crop) // 2 * 2
    y0 = (image.shape[0] - h) // 4 * 2
    x0 = (image.shape[1] - w) // 4 * 2
    return image[y0:y0 + h, x0:x0 + w]


def estimate_noise_sigma(image: NDArray, crop: int = SIGMA_CROP_PX) -> float:
    """
    Estimate the pixel noise sigma in counts with the Donoho-Johnstone estimator.

    The orthonormal Haar HH subband ``(a - b - c + d) / 2`` of 2x2 blocks keeps
    sigma for i.i.d. noise; its median absolute deviation / 0.6745 is robust to
    the structure that leaks into it. A center crop keeps the cost near 0.1 s per
    4k tile and stays within 3% of the full-tile estimate on RC2 tiles.
    """
    cropped = _center_crop(np.asarray(image), crop).astype(np.float64)
    hh = (cropped[0::2, 0::2] - cropped[0::2, 1::2] - cropped[1::2, 0::2] + cropped[1::2, 1::2]) / 2.0
    return float(np.median(np.abs(hh - np.median(hh))) / _MAD_TO_SIGMA)


def section_sigma(sigmas: Sequence[float]) -> float:
    """
    Combine per-tile sigma estimates into one section value (median, robust to a bad tile).

    Tiles with no measurable noise (estimate 0: overexposed, clipped at the camera maximum, or blank) say nothing
    about the detector noise, so the median is over the tiles that have some. When no tile has any the section
    sigma is 0, which ``make_crush_params`` stores losslessly.
    """
    if len(sigmas) == 0:
        raise ValueError("No sigma estimates to combine")

    values = np.asarray(sigmas, dtype=np.float64)
    measured = values[np.isfinite(values) & (values > 0)]
    if measured.size == 0:
        return 0.0
    return float(np.median(measured))


def sample_indices(count: int, max_samples: int = 16) -> list[int]:
    """Indices of up to ``max_samples`` tiles spread evenly over ``count`` tiles."""
    if count <= max_samples:
        return list(range(count))

    return sorted({round(float(i)) for i in np.linspace(0, count - 1, max_samples)})


def section_step(k: float, sigma: float) -> int:
    """The level-1 step (counts per code) of a section with noise ``sigma``: ``k * sigma`` rounded, at least 1."""
    return max(1, round(k * sigma))


def shading_quantum(params: CrushParams | None) -> float | None:
    """
    The crush quantum (counts) a shade field is judged in (``tile_shading.flagged``: the codes of a corrected uniform
    tile; the range in quanta is a diagnostic): the section's level-1 step, :func:`section_step` of the section's ``k``
    and ``sigma``. None for an uncrushed image (no params).

    ``params`` may be the filter's (level 1) or any level's ``nornir_crush`` chunk: every level keeps the section's
    ``k`` and ``sigma``, so all give the same quantum. Not a coarse level's own step: under ``LEVEL_RULE`` 1 the
    level-4 step is about ``k * sigma / 4``. RC3-v2's round-3 measurements (q001335) were made on level-4 tiles built
    before that rule, which held level-1 codes, so their chunk step was the level-1 step (1112: 395 counts, range
    5.54 q). The level rule's level-4 step (1112: 98.8 counts) gives 4x the range (22.2 q).
    """
    if params is None:
        return None
    return float(section_step(params.k, params.sigma))


def make_crush_params(sigma: float, section_max: float, source_dtype: DTypeLike,
                      k: float = DEFAULT_CRUSH_K, section_min: float = 0) -> CrushParams:
    """
    Build section parameters from the section sigma and observed intensity range.

    ``offset`` is 0 for unsigned data and the (negative) section minimum for signed
    data, so signed MRC tiles keep their low counts. Storage is 8 bits whenever the
    largest quotient fits, otherwise the fewest bits that hold it in a uint16.
    A sigma of 0 (no measurable noise, e.g. an overexposed section) gives step 1: the counts are kept losslessly.
    """
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"Noise sigma must be a non-negative finite number, got {sigma}")

    step = section_step(k, sigma)
    offset = min(0, math.floor(section_min)) if np.issubdtype(np.dtype(source_dtype), np.signedinteger) else 0
    largest_code = int(max(0.0, section_max - offset) // step)
    bits = 8 if largest_code <= 255 else max(9, largest_code.bit_length())
    if bits > 16:
        raise ValueError(f"Crushed codes need {bits} bits (step {step}); refusing to store them")

    return CrushParams(k=float(k), step=step, sigma=float(sigma), offset=offset, bits=bits,
                       source_dtype=np.dtype(source_dtype).name)


def gain_corrected_counts(image: NDArray, gain: float, shading: Sequence[float] | None = None) -> NDArray:
    """Raw counts divided by the tile's brightness *gain* and shade field (float64 for wide sources, else float32)."""
    values = np.asarray(image)
    working = np.float64 if values.dtype.itemsize > 2 else np.float32
    out = values.astype(working) / working(gain)
    if shading is not None:
        tile_shading.divide_by_field(out, shading)
    return out


def source_clip_value(dtype: DTypeLike) -> int | None:
    """The value a camera writes for a clipped (saturated) pixel: the maximum of an unsigned integer *dtype*, else None."""
    dt = np.dtype(dtype)
    return int(np.iinfo(dt).max) if np.issubdtype(dt, np.unsignedinteger) else None


def clipped_fraction(image: NDArray) -> float:
    """Fraction of *image*'s pixels at the source maximum (clipped by the camera); 0 for signed or float images."""
    values = np.asarray(image)
    clip = source_clip_value(values.dtype)
    if clip is None or values.size == 0:
        return 0.0
    return float(np.count_nonzero(values == clip)) / values.size


def crush(image: NDArray, params: CrushParams, gain: float = 1.0, shading: Sequence[float] | None = None) -> NDArray:
    """
    Quantize raw counts to codes; values outside ``[offset, offset + max_code * step]`` are clipped.

    With a *gain* other than 1 the counts are divided by it first (gain-first crush): a tile that is dim by *gain* is
    quantized in the units of the section's brighter tiles, instead of with a step that is several of its own noise
    sigmas wide. A pixel the camera clipped (the source maximum) is not divided: its true count is unknown, and
    dividing it by each tile's gain gave every tile's overexposed film a different level (RC3 1606 striped). It keeps
    the code of the clip value, the same in every tile, and no divided pixel codes above it: nothing is brighter than
    what the camera saturates at (RC3 1606: near-clipped film divided by gains of about 0.5 ramped past the clip).
    *shading*, the tile's own shade field (``section_brightness``), is divided out with the gain.
    """
    if gain == 1.0 and shading is None:
        shifted = np.asarray(image).astype(np.int64) - params.offset
        np.clip(shifted, 0, None, out=shifted)
        codes = shifted // params.step
    else:
        shifted = gain_corrected_counts(image, gain, shading)
        shifted -= params.offset
        np.clip(shifted, 0, None, out=shifted)
        codes = np.floor(shifted / params.step).astype(np.int64)
        clip = source_clip_value(np.asarray(image).dtype)
        if clip is not None:
            clip_code = max(0, clip - params.offset) // params.step
            np.minimum(codes, clip_code, out=codes)
            codes[np.asarray(image) == clip] = clip_code
    np.clip(codes, 0, params.max_code, out=codes)
    return codes.astype(params.storage_dtype)


def uncrush(codes: NDArray, params: CrushParams, dtype: Any = np.float32) -> NDArray:
    """Approximate raw counts from codes: the center of each code's bin."""
    return (np.asarray(codes).astype(np.float64) * params.step + params.step / 2.0 + params.offset).astype(dtype)


def measured_code_counts(params: CrushParams, code_histogram: NDArray) -> NDArray | None:
    """
    A copy of a section's code histogram (float64) holding only measured pixels, or None when it has under 3 bins.

    Bin 0 (the empty section edge and everything clipped below the offset), the top code (everything clipped above
    it) and the code of the camera's clip value are zeroed: they hold clipped pixels, not measured tissue, so a hole
    or a saturated area larger than a range cutoff fraction would otherwise set the range.
    """
    counts = np.array(code_histogram, dtype=np.float64)
    if counts.size < 3:
        return None
    counts[0] = 0
    counts[-1] = 0
    clip = source_clip_value(params.source_dtype)
    if clip is not None:
        clip_code = int(max(0, clip - params.offset) // params.step)
        if 0 < clip_code < counts.size:
            counts[clip_code] = 0
    return counts


def level_code_range(params: CrushParams, code_histogram: NDArray) -> tuple[int, int] | None:
    """
    Level-1 codes at the ``LEVEL_RANGE_FRACTIONS`` (p0.1, p99.9) of a section's code histogram, or None when empty.

    Only measured pixels count (:func:`measured_code_counts`).
    """
    counts = measured_code_counts(params, code_histogram)
    if counts is None:
        return None
    total = float(counts.sum())
    if total <= 0:
        return None
    cumulative = np.cumsum(counts)
    (low_fraction, high_fraction) = LEVEL_RANGE_FRACTIONS
    low = int(np.searchsorted(cumulative, total * low_fraction, side='left'))
    high = int(np.searchsorted(cumulative, total * high_fraction, side='left'))
    return low, max(low, high)


def level_params(params: CrushParams, code_histogram: NDArray, downsample: float) -> CrushParams:
    """
    The 8-bit quantization of a section's images at *downsample*, from its level-1 *params* and code histogram.

    Averaging ``downsample x downsample`` pixels divides the noise by *downsample*, so a coarser level resolves
    steps that the level-1 step (``k * sigma``) rounds away: tissue spanning 17 sigma kept about 5 codes at ds64.
    With ``lo``, ``hi`` the counts (bin centres, as :func:`uncrush`) of the histogram's p0.1 and p99.9 codes
    (:func:`level_code_range`):

        step = max(k * sigma / downsample, (hi - lo) / 255),  offset = lo,  bits = 8

    so a level is never finer than its averaged noise and never needs more than 8 bits. Counts outside
    ``lo``-``hi`` clip at coarse levels only. Level 1 (``downsample <= 1``) returns *params* unchanged.
    Raises ValueError when the histogram holds no tissue.
    """
    downsample = float(downsample)
    if downsample <= 1:
        return params
    code_range = level_code_range(params, code_histogram)
    if code_range is None:
        raise ValueError("The code histogram holds no pixels between its clipped codes")
    (low, high) = (float(v) for v in uncrush(np.asarray(code_range), params, dtype=np.float64))
    level_max_code = (1 << LEVEL_BITS) - 1
    step = max(params.k * params.sigma / downsample, (high - low) / level_max_code)
    if not step > 0:
        # No measurable noise (sigma 0, a lossless section) and a single code of tissue: any positive step holds it.
        step = float(params.step) / downsample
    return dataclasses.replace(params, step=float(step), offset=float(low), bits=LEVEL_BITS)


def counts_for_resampling(codes: NDArray, params: CrushParams) -> NDArray:
    """
    Float32 counts of *codes* for shrinking a level: :func:`uncrush`, except that code 0 decodes to the offset.

    Code 0 holds every count clipped below the offset (at coarse levels, the empty section edge outside ``lo``), so
    its bin's lower edge is its value: decoded at the bin centre, empty space climbed one code per coarser level.
    Computed in float32 (a 4k tile is 64 MB, not 128 MB in float64); counts below 2**24 are exact to 1e-3.
    """
    values = np.asarray(codes)
    counts = values.astype(np.float32)
    counts *= np.float32(params.step)
    counts += np.float32(params.step / 2.0 + params.offset)
    counts[values == 0] = np.float32(params.offset)
    return counts


def quantize_counts(counts: NDArray, params: CrushParams) -> NDArray:
    """Codes of float *counts*: ``clip(floor((counts - offset) / step), 0, max_code)``, in the storage dtype."""
    codes = np.floor((np.asarray(counts, dtype=np.float64) - params.offset) / params.step)
    np.clip(codes, 0, params.max_code, out=codes)
    return codes.astype(params.storage_dtype)


def convert_codes(values: Any, source: CrushParams, target: CrushParams) -> Any:
    """
    Codes (or fractional code positions, e.g. a display window) of *source* expressed as codes of *target*.

    Both are the same counts, ``(code + 0.5) * step + offset``; the mapping is linear, so a window or a lookup
    table built in level-1 codes carries over to any level.
    """
    counts = (np.asarray(values, dtype=np.float64) + 0.5) * source.step + source.offset
    converted = (counts - target.offset) / target.step - 0.5
    return float(converted) if np.ndim(converted) == 0 else converted


def resample_codes(codes: NDArray, source: CrushParams, target: CrushParams, size: tuple[int, int],
                   box: tuple[float, float, float, float] | None = None,
                   resample: Image.Resampling = Image.Resampling.LANCZOS) -> NDArray:
    """
    Resize codes held in *source* to *size* (width, height) and return codes of *target*.

    The codes are decoded to counts (:func:`counts_for_resampling`), resized in float (Pillow mode ``F``, *box* as
    in ``Image.resize``) and quantized once with *target* (:func:`quantize_counts`): never rounded to the source
    step. Host-only: NumPy and Pillow.
    """
    return resize_counts_to_codes(counts_for_resampling(codes, source), target, size, box=box, resample=resample)


def resize_counts_to_codes(counts: NDArray, target: CrushParams, size: tuple[int, int],
                           box: tuple[float, float, float, float] | None = None,
                           resample: Image.Resampling = Image.Resampling.LANCZOS) -> NDArray:
    """Resize float32 *counts* to *size* (width, height) in Pillow mode ``F`` and quantize them with *target*."""
    with Image.fromarray(np.asarray(counts, dtype=np.float32)) as image, \
            image.resize(size, resample=resample, box=box) as resized:
        shrunk = np.asarray(resized, dtype=np.float32)
    return quantize_counts(shrunk, target)


def level_chunk_text(source_text: str | None, params: CrushParams) -> str:
    """
    The ``nornir_crush`` chunk of an image quantized with *params*, made from its source image's chunk.

    Keeps the source's other keys (the tile's ``gain`` from TileGains, a gain-first import's diagnostics) and
    recomputes ``effective_step`` and ``effective_offset`` (see ``tile_gains.stamp_gain_png``) for the new step.
    """
    values: dict[str, Any] = json.loads(source_text) if source_text else {}
    values.update(dataclasses.asdict(params))
    gain = values.get('gain')
    if gain:
        values['effective_step'] = params.step / gain
        values['effective_offset'] = (params.step / 2.0 + params.offset) / gain
    return json.dumps(values, sort_keys=True)


def shrink_crushed_file(source_path: str, target_path: str, scale: float, source: CrushParams,
                        target: CrushParams) -> None:
    """
    Shrink one crushed image file by *scale* into an image quantized with *target* (see :func:`resample_codes`).

    The source is decoded with the parameters in its own ``nornir_crush`` chunk (what it holds), else with
    *source*. The output size is the source size times *scale*, rounded, as ``nornir_imageregistration.Shrink``.
    Its chunk is the source's, with *target*'s parameters (:func:`level_chunk_text`); a ``nornir_shade`` chunk
    (``tile_shading.SHADE_PNG_TEXT_KEY``) is copied unchanged. Top-level and picklable for process pools. Host-only:
    file I/O.

    The source read retries transient share errors on the write schedule (``io_retry``): RC1_Crush 228 on storage2,
    2026-12-09, failed level 002 on EAGAIN reading four level-001 tiles.
    """
    def read_source() -> tuple[str | None, str | None, NDArray, tuple[int, int]]:
        with Image.open(source_path) as im:
            text = getattr(im, 'text', {})
            return (text.get(PNG_TEXT_KEY), text.get(tile_shading.SHADE_PNG_TEXT_KEY), np.asarray(im),
                    (round(im.size[0] * scale), round(im.size[1] * scale)))

    source_text, shade_text, codes, size = call_with_io_retry(read_source, attempts=WRITE_ATTEMPTS,
                                                              base_delay=WRITE_BASE_DELAY,
                                                              description=f'read of {source_path}')
    held = CrushParams.from_json(source_text) if source_text else source
    shrunk = resample_codes(codes, held, target, (max(1, size[0]), max(1, size[1])))
    del codes
    chunk_text = level_chunk_text(source_text, target)
    # The source's nornir_shade chunk (the section's shade field) is copied as it is: it holds for every level.
    # Retried when a network share refuses the write for a moment (EAGAIN, EBUSY).
    write_with_io_retry(target_path, lambda path: save_crushed_png(path, shrunk, target, chunk_text, shade_text))


def crush_chunk_text(params: CrushParams, solved_gain: float | None = None, corrected: bool = True,
                     shading: Sequence[float] | None = None) -> str:
    """
    JSON of a tile's ``nornir_crush`` chunk: the section parameters, plus a gain-first tile's own diagnostics.

    *solved_gain* is the brightness gain measured from the overlaps before the crush.  *corrected* is False when the
    tile was too dim to amplify (see ``MIN_CORRECTABLE_GAIN``) and was quantized as it was captured. *shading* is the
    shade field the tile was divided by.
    """
    if solved_gain is None:
        return params.to_json()
    values = dataclasses.asdict(params)
    values[IMPORT_GAIN_KEY] = round(float(solved_gain), 6)
    values[IMPORT_GAIN_CORRECTED_KEY] = bool(corrected)
    if shading is not None:
        values[IMPORT_SHADING_KEY] = [round(float(c), 6) for c in shading]
    return json.dumps(values, sort_keys=True)


def save_crushed_png(path: str, codes: NDArray, params: CrushParams, chunk_text: str | None = None,
                     shade_text: str | None = None) -> None:
    """
    Write codes as a greyscale PNG carrying the parameters in a ``nornir_crush`` tEXt chunk (or *chunk_text*), and
    *shade_text*, when given, in a ``nornir_shade`` chunk (``tile_shading.SHADE_PNG_TEXT_KEY``). Both precede the
    image data.
    """
    info = PngInfo()
    info.add_text(PNG_TEXT_KEY, params.to_json() if chunk_text is None else chunk_text)
    if shade_text is not None:
        info.add_text(tile_shading.SHADE_PNG_TEXT_KEY, shade_text)
    # Pillow infers 'L' from uint8 and 'I;16' from uint16.
    codes = np.ascontiguousarray(codes, dtype=params.storage_dtype)
    with Image.fromarray(codes) as im:
        im.save(path, format='PNG', compress_level=PNG_COMPRESS_LEVEL, pnginfo=info)


def read_crush_params(path: str) -> CrushParams | None:
    """Parameters stored in a crushed PNG, or None for any other image."""
    with Image.open(path) as im:
        text = getattr(im, 'text', {}).get(PNG_TEXT_KEY)

    return CrushParams.from_json(text) if text else None


def unit_gain_correction(chunk_text: str | None) -> tuple[float, float] | None:
    """
    Scale and bias that apply a tile's gain to its codes loaded as ``code / max_code``.

    TileGains records a tile's gain in its ``nornir_crush`` chunk; gain-corrected counts are
    ``(code * step + step / 2 + offset) / gain``. The same counts as codes of the section quanta with
    gain 1, divided by ``max_code``, are ``unit * scale + bias``, so assembly corrects a crushed tile
    without inflating it to counts. None when the chunk has no gain or a gain of 1.
    """
    if not chunk_text:
        return None
    gain = json.loads(chunk_text).get('gain')
    if gain is None or gain == 1 or gain <= 0:
        return None
    params = CrushParams.from_json(chunk_text)
    half_step_and_offset = 0.5 + params.offset / params.step  # in codes
    return 1.0 / gain, half_step_and_offset * (1.0 / gain - 1.0) / params.max_code


def apply_unit_shading(image: NDArray, chunk_text: str | None, coefficients: Sequence[float]) -> bool:
    """
    Divide, in place, a crushed tile loaded as ``code / max_code`` (gain already applied) by the section's shade field
    (``tile_shading``; plan ``tile_shading_correction``, phase 2). False, and ``image`` unchanged, when the tile has no
    ``nornir_crush`` chunk (nothing to convert codes with).

    The counts of a gain-corrected code are ``(code + h) * step`` with ``h = 0.5 + offset / step``; divided by the
    field ``f`` and written back as codes of the same quanta, ``unit`` becomes ``(unit + k) / f - k`` with
    ``k = h / max_code``: the per-pixel form of :func:`unit_gain_correction`. ``coefficients`` are the normalized field
    (mean 1 over the tile), evaluated on the tile's own shape whatever its level. A float16 image (assembly's dtype) is
    worked in float32 and written back once: faster than mixed-precision in-place arithmetic and no float16 rounding
    between the steps. Host-only (NumPy).
    """
    if not chunk_text:
        return False
    params = CrushParams.from_json(chunk_text)
    inverse = tile_shading.inverse_field(tuple(float(c) for c in coefficients), int(image.shape[0]),
                                         int(image.shape[1]))
    k = np.float32((0.5 + params.offset / params.step) / params.max_code)
    work = image if image.dtype.itemsize >= 4 else image.astype(np.float32)
    work += k
    work *= inverse
    work -= k
    if work is not image:
        image[...] = work
    return True


def tile_metadata_corrections(texts: Mapping[str, str], shading: Sequence[float] | None = None
                              ) -> tuple[str, Sequence[float] | None] | None:
    """
    What a reader applies to a crushed tile from its own PNG chunks: its ``nornir_crush`` chunk text and the shade
    coefficients (*shading* when given, else the ``nornir_shade`` chunk's whatever its flag, else None; James,
    2026-12-14: every section is corrected).
    None when the tile has no ``nornir_crush`` chunk, or neither a gain nor a shade field to apply.
    """
    crush_text = texts.get(PNG_TEXT_KEY)
    if not crush_text:
        return None
    if shading is None:
        shade_text = texts.get(tile_shading.SHADE_PNG_TEXT_KEY)
        if shade_text:
            shading = tile_shading.ShadeChunk.from_text(shade_text).coefficients
    if shading is None and unit_gain_correction(crush_text) is None:
        return None
    return crush_text, shading


def apply_tile_metadata(image: NDArray, codes: NDArray, crush_text: str, shading: Sequence[float] | None,
                        unit_max: float) -> None:
    """
    Correct, in place, a crushed tile loaded as ``code / unit_max`` by the gain in its ``nornir_crush`` chunk and,
    when given, the shade field (:func:`unit_gain_correction`, :func:`apply_unit_shading`); the result stays in the
    caller's unit (``code / unit_max``, gain 1, no shading). *codes* is the tile as stored.

    Pixels stored at code 0 or ``max_code`` are clipped (no measured value: dark debris, holes the beam saturates).
    After shading they are set to the tile's corrected minimum or maximum, so they stay uniform extrema that
    ``CreateExtremaMask`` leaves out of registration, as before the field was applied. Host-only (NumPy).
    """
    params = CrushParams.from_json(crush_text)
    to_code_unit = float(unit_max) / params.max_code
    if to_code_unit != 1.0:
        image *= to_code_unit
    correction = unit_gain_correction(crush_text)
    if correction is not None:
        image *= correction[0]
        image += correction[1]
    if shading is not None:
        apply_unit_shading(image, crush_text, shading)
        low = codes == 0
        if low.any():
            image[low] = image.min()
        high = codes >= params.max_code
        if high.any():
            image[high] = image.max()
    if to_code_unit != 1.0:
        image /= to_code_unit


#: Raw-tile reads retry transient share errors (EBUSY/EAGAIN) this many times in all, waiting
#: RAW_READ_BASE_DELAY seconds before the first retry and doubling: 0.5 + 1 + 2 + 4 = 7.5 s at most.
RAW_READ_ATTEMPTS = 5
RAW_READ_BASE_DELAY = 0.5


def _load_raw_tile_once(path: str) -> NDArray:
    with Image.open(path) as im:
        return np.asarray(im)


def load_raw_tile(path: str) -> NDArray:
    """Load a source tile with its native integer dtype (no contrast, masking or rescaling).

    Retries transient share errors (``io_retry``): a raw TIF on an SMB share can answer EBUSY for a
    moment and read fine seconds later, and one refusal used to abort a whole section import.
    """
    return call_with_io_retry(lambda: _load_raw_tile_once(path), attempts=RAW_READ_ATTEMPTS,
                              base_delay=RAW_READ_BASE_DELAY, description=path)


@dataclasses.dataclass
class CrushTileStats:
    """What one crushed tile contained: built during conversion, so no separate histogram pass is needed."""
    code_histogram: NDArray  # count of pixels per code, length max_code + 1
    clipped_high: int  # raw values above the top code (stored as max_code)
    clipped_low: int  # raw values below the offset (stored as 0)
    #: Count per code of the tile's tissue pixels only (outside its blank mask), None when the tile had no mask.
    tissue_histogram: NDArray | None = None


def expand_block_mask(blank: NDArray, factor: int, shape: tuple[int, ...]) -> NDArray:
    """
    Full-resolution mask of an image of ``shape`` from a mask of its ``factor`` x ``factor`` blocks.

    Pixel (y, x) takes block (y // factor, x // factor); pixels past the last whole block (the remainder that
    ``section_brightness.reduce_tile`` leaves out) take the last block of their row or column.
    """
    blank = np.asarray(blank, dtype=bool)
    rows = np.minimum(np.arange(shape[0]) // factor, blank.shape[0] - 1)
    columns = np.minimum(np.arange(shape[1]) // factor, blank.shape[1] - 1)
    return blank[np.ix_(rows, columns)]


def tissue_code_histogram(codes: NDArray, params: CrushParams, blank: NDArray | None,
                          blank_factor: int) -> NDArray | None:
    """Count per code of the pixels outside ``blank`` (a block mask, ``expand_block_mask``); None without a mask."""
    if blank is None:
        return None
    keep = ~expand_block_mask(blank, blank_factor, codes.shape)
    return np.bincount(np.asarray(codes)[keep].ravel(), minlength=params.max_code + 1)


def crush_tile_to_file(source_path: str, target_path: str, params: CrushParams, flip: bool = False,
                       gain: float = 1.0, solved_gain: float | None = None,
                       shade_text: str | None = None, shading: Sequence[float] | None = None,
                       blank: NDArray | None = None, blank_factor: int = 1) -> CrushTileStats:
    """
    Crush one source tile file into a target PNG and return the tile's code histogram and clip counts.

    Top-level and picklable so process pools can run it. ``flip`` mirrors rows,
    matching ``Flip`` in ``ConvertImagesInDict`` (``xp.flip(image, 0)``).  ``gain`` is the divisor applied before
    quantizing; ``solved_gain`` (gain-first imports) is recorded in the tile's chunk. ``shade_text``, the section's
    ``nornir_shade`` chunk (``tile_shading.ShadeChunk``), is written with the tile when given. ``shading``, the tile's
    own shade field, is divided out before quantizing. ``blank`` is the tile's block mask of areas without tissue
    (``section_brightness``, ``blank_factor`` pixels per block, same orientation as the flipped tile); with it the
    stats also hold the tissue-only histogram.
    """
    image = load_raw_tile(source_path)
    if flip:
        image = np.flip(image, 0)

    os.makedirs(os.path.dirname(target_path) or '.', exist_ok=True)
    codes = crush(image, params, gain, shading)
    save_crushed_png(target_path, codes, params,
                     None if solved_gain is None else crush_chunk_text(params, solved_gain, gain == solved_gain, shading),
                     shade_text)
    shifted = (np.asarray(image).astype(np.int64) if gain == 1.0 and shading is None
               else gain_corrected_counts(image, gain, shading)) - params.offset
    return CrushTileStats(code_histogram=np.bincount(codes.ravel(), minlength=params.max_code + 1),
                          clipped_high=int(np.count_nonzero(shifted >= (params.max_code + 1) * params.step)),
                          clipped_low=int(np.count_nonzero(shifted < 0)),
                          tissue_histogram=tissue_code_histogram(codes, params, blank, blank_factor))


def codes_from_unit_image(image: NDArray, params: CrushParams) -> NDArray:
    """
    Round an image of codes scaled to 0-1 by ``max_code`` back to stored codes.

    Assembly loads crushed tiles with ``value_scale=max_code`` (one shared unit, no stretch),
    so interpolated and composited pixels are ``code / max_code``; this is the single
    rounding step. Host-only: accepts NumPy or CuPy and returns NumPy.
    """
    if hasattr(image, 'get'):
        image = image.get()
    scaled = np.rint(np.asarray(image, dtype=np.float32) * params.max_code)
    np.clip(scaled, 0, params.max_code, out=scaled)
    return scaled.astype(params.storage_dtype)


_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


_STAMP_HEAD_BYTES = 1 << 16


def _png_has_crush_text(data: bytes) -> bool:
    """True when a tEXt chunk keyed ``nornir_crush`` precedes the image data."""
    pos = len(_PNG_SIGNATURE)
    while pos + 8 <= len(data):
        length, chunk_type = struct.unpack('>I4s', data[pos:pos + 8])
        if chunk_type == b'IDAT':
            return False
        if chunk_type == b'tEXt' and data[pos + 8:pos + 8 + length].split(b'\0', 1)[0] == PNG_TEXT_KEY.encode():
            return True
        pos += 12 + length
    return False


def stamp_crush_png(path: str, params: CrushParams) -> bool:
    """
    Add the ``nornir_crush`` tEXt chunk to an existing PNG without decoding its pixels.

    For crushed tiles written before pyramid levels carried the chunk. The chunk goes right
    after IHDR and the file is replaced atomically. Returns False when the file already has
    the chunk. Raises ValueError for a file that is not a PNG.
    """
    with open(path, 'rb') as f:
        # Pillow writes text chunks before the image data, so the head usually settles it
        # without reading a full-resolution tile over the network.
        data = f.read(_STAMP_HEAD_BYTES)
        if not data.startswith(_PNG_SIGNATURE):
            raise ValueError(f'Not a PNG file: {path}')
        if _png_has_crush_text(data):
            return False
        data += f.read()
    if _png_has_crush_text(data):
        return False

    ihdr_length = struct.unpack('>I', data[8:12])[0]
    insert_at = len(_PNG_SIGNATURE) + 12 + ihdr_length
    body = b'tEXt' + PNG_TEXT_KEY.encode('latin-1') + b'\0' + params.to_json().encode('latin-1')
    chunk = struct.pack('>I', len(body) - 4) + body + struct.pack('>I', zlib.crc32(body) & 0xFFFFFFFF)

    temp_path = path + '.crushstamp'
    with open(temp_path, 'wb') as f:
        f.write(data[:insert_at])
        f.write(chunk)
        f.write(data[insert_at:])
    os.replace(temp_path, path)
    return True
