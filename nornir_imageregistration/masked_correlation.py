"""Masked registration: band-pass on valid pixels, then masked normalized cross-correlation.

Registration used to replace masked pixels (and padding, and rotation corners) with random noise and
then run a partly whitened phase correlation. Near a tissue edge the window is then partly noise: the
true peak weakens, edge and noise peaks can win, and the result changes from run to run. Here the
masked pixels are left out instead:

* :func:`masked_bandpass` is a difference of two normalized convolutions (Knutsson & Westin 1993):
  each low-pass is ``G*(I*M) / G*M``, so the mask edge and the image border do not leak into the
  filtered image. It plays the role the 0.65 spectral whitening had (suppress the low frequencies that
  dominate a plain NCC, and the pixel noise).
* :func:`masked_ncc_surface` is Padfield's masked NCC (IEEE TIP 21(5), 2012): the Pearson correlation
  at every shift, over only the pixels valid in both images, from six forward FFTs.

Both work on a single ``(h, w)`` image or a ``(N, h, w)`` stack, on NumPy or CuPy. Shifts follow the
:class:`AlignmentRecord` convention used by :func:`phasecorrelation.find_offset`: the offset moves the
moving image's centre onto the fixed image's centre. See ``docs/publication_notes.md``.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import scipy.fft
from numpy.typing import NDArray

import nornir_imageregistration

try:
    import cupy as cp
    import cupyx
except (ModuleNotFoundError, ImportError):
    import nornir_imageregistration.cupy_thunk as cp
    import nornir_imageregistration.cupyx_thunk as cupyx

from nornir_imageregistration.batched_phase_correlation import batched_find_peak
from nornir_imageregistration.peak_uniqueness import DEFAULT_PEAK_RATIO_EXCLUSION_RADIUS
from nornir_imageregistration.phasecorrelation import find_peak

# Normalized convolution: where the blurred mask falls below this fraction of its full value the local
# estimate rests on too few valid pixels, and the filtered pixel is treated as masked.
BANDPASS_MIN_SUPPORT: float = 0.1

# A shift's overlap must be at least this fraction of the smaller image's valid pixel count.
DEFAULT_MIN_OVERLAP_FRACTION: float = 0.25

# Variance below this fraction of the image's own variance (per overlap pixel) is flat: no NCC there.
_FLAT_VARIANCE_FRACTION: float = 1e-6


def default_bandpass_sigmas(shape: tuple[int, ...]) -> tuple[float, float]:
    """Low and high band-pass sigmas for a window of *shape*: pixel noise, and 1/16 of the short side."""
    short_side = float(min(shape[-2], shape[-1]))
    return 1.0, max(4.0, short_side / 16.0)


def _working_dtype(*arrays) -> np.dtype:
    """float32 when every input is float32 or narrower (refine cell stacks), else float64.

    Follows the caller's precision like ``batched_find_offset``: float32 halves the FFT and filter
    cost, and the band-passed values have near-zero mean, so the one-pass variance terms keep their
    precision. Integer and float64 inputs stay in float64.
    """
    if all(np.issubdtype(a.dtype, np.floating) and np.dtype(a.dtype).itemsize <= 4 for a in arrays):
        return np.dtype(np.float32)
    return np.dtype(np.float64)


# Gaussian filtering of a NumPy (N, h, w) stack is split across this many threads. SciPy's ndimage
# filters release the GIL; on 256 cells of 128 px, 8 threads were 6.5x faster than one (workstation,
# 32 cores). The FFTs already use every core (``workers=-1``).
_FILTER_THREADS: int = max(1, min(8, os.cpu_count() or 1))
_filter_pool: ThreadPoolExecutor | None = None
_filter_pool_lock = threading.Lock()


def _gaussian_filter_stack(nd, array, sigma, xp):
    """``nd.gaussian_filter`` with constant-0 edges; NumPy stacks are filtered in chunks on a thread pool."""
    if xp is not np or array.ndim != 3 or array.shape[0] < 2 or _FILTER_THREADS < 2:
        return nd.gaussian_filter(array, sigma=sigma, mode='constant', cval=0.0)
    global _filter_pool
    with _filter_pool_lock:
        if _filter_pool is None:
            _filter_pool = ThreadPoolExecutor(max_workers=_FILTER_THREADS, thread_name_prefix='masked-bandpass')
    out = np.empty_like(array)
    bounds = np.linspace(0, array.shape[0], min(_FILTER_THREADS, array.shape[0]) + 1).astype(int)

    def run(i: int) -> None:
        lo, hi = bounds[i], bounds[i + 1]
        nd.gaussian_filter(array[lo:hi], sigma=sigma, mode='constant', cval=0.0, output=out[lo:hi])

    list(_filter_pool.map(run, range(len(bounds) - 1)))
    return out


def _ndimage(array):
    """SciPy or CuPyX ndimage, following *array*."""
    return cupyx.scipy.get_array_module(array).ndimage


def _valid_lowpass(image_times_mask, mask_float, sigma: float):
    """Normalized-convolution low-pass: ``G*(I*M) / G*M``, plus the support ``G*M``."""
    nd = _ndimage(image_times_mask)
    sig = (0.0, sigma, sigma) if image_times_mask.ndim == 3 else (sigma, sigma)
    xp = cp.get_array_module(image_times_mask)
    blurred = _gaussian_filter_stack(nd, image_times_mask, sig, xp)
    support = _gaussian_filter_stack(nd, mask_float, sig, xp)
    lowpass = xp.where(support > 0, blurred / xp.maximum(support, 1e-12), 0.0)
    return lowpass, support


def masked_bandpass(image: NDArray, mask: NDArray[np.bool_] | None,
                    sigma_lo: float, sigma_hi: float) -> tuple[NDArray, NDArray[np.bool_]]:
    """Band-pass *image* using only its valid pixels.

    :param image: ``(h, w)`` or ``(N, h, w)``.
    :param mask: True where the pixel is valid; None means every finite pixel is valid.
    :param sigma_lo: Gaussian sigma of the noise low-pass (pixels).
    :param sigma_hi: Gaussian sigma of the background that is subtracted (pixels).
    :return: ``(filtered, valid)``: zero and False where the pixel was masked or the high-sigma
        estimate has less than ``BANDPASS_MIN_SUPPORT`` support.
    """
    xp = cp.get_array_module(image)
    dtype = _working_dtype(image)
    image = xp.asarray(image, dtype=dtype)
    finite = xp.isfinite(image)
    valid = finite if mask is None else (xp.asarray(mask, dtype=bool) & finite)
    mask_float = valid.astype(dtype)
    image_times_mask = xp.where(valid, image, 0.0)

    low, _ = _valid_lowpass(image_times_mask, mask_float, sigma_lo)
    background, support = _valid_lowpass(image_times_mask, mask_float, sigma_hi)
    valid = valid & (support >= BANDPASS_MIN_SUPPORT)
    filtered = xp.where(valid, low - background, 0.0)
    return filtered, valid


def _flat_tolerance(values, valid, xp):
    """Per-image variance scale, broadcastable against a surface, for the flat-overlap test."""
    axes = (-2, -1)
    count = xp.maximum(valid.sum(axis=axes, keepdims=True), 1)
    mean = values.sum(axis=axes, keepdims=True) / count
    var = (xp.where(valid, values - mean, 0.0) ** 2).sum(axis=axes, keepdims=True) / count
    # Floor at tiny / fraction so the product is never subnormal (float32 underflow warnings).
    return xp.maximum(var, float(np.finfo(var.dtype).tiny) / _FLAT_VARIANCE_FRACTION) * _FLAT_VARIANCE_FRACTION


def masked_ncc_surface(fixed: NDArray, fixed_mask: NDArray[np.bool_] | None,
                       moving: NDArray, moving_mask: NDArray[np.bool_] | None,
                       min_overlap_fraction: float = DEFAULT_MIN_OVERLAP_FRACTION,
                       ) -> tuple[NDArray, NDArray]:
    """Masked NCC (Padfield 2012) of *moving* against *fixed* at every integer shift.

    :param fixed: ``(h1, w1)`` or ``(N, h1, w1)``.
    :param moving: ``(h2, w2)`` or ``(N, h2, w2)``.
    :param fixed_mask: True = valid. None = every finite pixel.
    :param min_overlap_fraction: Shifts whose overlap has fewer valid pixels than this fraction of
        the smaller image's valid count are invalid.
    :return: ``(ncc, overlap)``, both of shape ``(..., h1 + h2 - 1, w1 + w2 - 1)`` with the
        ``fftshift`` layout of a phase-correlation surface: index ``(h // 2, w // 2)`` is the moving
        origin on the fixed origin, and :func:`phasecorrelation.find_peak` returns the moving
        origin's position in fixed coordinates. Invalid shifts are NaN in *ncc*.
    """
    xp = cp.get_array_module(fixed)
    dtype = _working_dtype(fixed, moving)
    fixed = xp.asarray(fixed, dtype=dtype)
    moving = xp.asarray(moving, dtype=dtype)
    size = _correlation_size(fixed.shape, moving.shape)
    fixed_side = _SideSpectra.create(fixed, fixed_mask, size, dtype)
    moving_side = _SideSpectra.create(moving, moving_mask, size, dtype)
    return _ncc_from_spectra(fixed_side, moving_side, size, min_overlap_fraction, xp)


def _correlation_size(fixed_shape: tuple[int, ...], moving_shape: tuple[int, ...]) -> tuple[int, int]:
    """FFT size for a linear (not circular) correlation of the two images."""
    return (scipy.fft.next_fast_len(fixed_shape[-2] + moving_shape[-2] - 1, real=True),
            scipy.fft.next_fast_len(fixed_shape[-1] + moving_shape[-1] - 1, real=True))


def _rfft2(a, size: tuple[int, int], xp):
    """Real 2-D FFT over the last two axes, zero-padded to *size*; SciPy on all cores for NumPy."""
    if xp is np:
        return scipy.fft.rfft2(a, s=size, axes=(-2, -1), workers=-1)
    return xp.fft.rfft2(a, s=size, axes=(-2, -1))


def _irfft2(a_hat, size: tuple[int, int], xp):
    """Inverse of :func:`_rfft2`."""
    if xp is np:
        return scipy.fft.irfft2(a_hat, s=size, axes=(-2, -1), workers=-1)
    return xp.fft.irfft2(a_hat, s=size, axes=(-2, -1))


class _SideSpectra(NamedTuple):
    """One image's part of Padfield's masked NCC: spectra of I*M, I^2*M and M, and its gate inputs."""
    shape: tuple[int, ...]
    values_hat: NDArray
    squares_hat: NDArray
    mask_hat: NDArray
    valid_count: NDArray
    flat_tolerance: NDArray

    @staticmethod
    def create(image: NDArray, mask: NDArray[np.bool_] | None, size: tuple[int, int], dtype) -> _SideSpectra:
        """Spectra of *image* (valid where *mask* and finite), zero-padded to *size*, computed in *dtype*."""
        xp = cp.get_array_module(image)
        image = xp.asarray(image, dtype=dtype)
        valid = xp.isfinite(image) if mask is None else (xp.asarray(mask, dtype=bool) & xp.isfinite(image))
        values = xp.where(valid, image, 0.0).astype(dtype, copy=False)
        return _SideSpectra(tuple(image.shape), _rfft2(values, size, xp), _rfft2(values * values, size, xp),
                            _rfft2(valid.astype(dtype), size, xp), valid.sum(axis=(-2, -1), keepdims=True),
                            _flat_tolerance(values, valid, xp))


def _ncc_from_spectra(fixed: _SideSpectra, moving: _SideSpectra, size: tuple[int, int],
                      min_overlap_fraction: float, xp,
                      centre_k: tuple[int, int] = (0, 0)) -> tuple[NDArray, NDArray]:
    """The masked NCC surface and overlap count from both sides' spectra; see :func:`masked_ncc_surface`.

    *centre_k* is the shift k at the surface's centre index (see :func:`_centre_crop`).
    """
    def corr(a_hat, b_hat):
        # sum_x a(x) b(x + k): the conjugate sits on the fixed side, as in fft_phase_correlation.
        return _irfft2(xp.conj(a_hat) * b_hat, size, xp)

    overlap = xp.rint(corr(fixed.mask_hat, moving.mask_hat))
    sum_f = corr(fixed.values_hat, moving.mask_hat)
    sum_f2 = corr(fixed.squares_hat, moving.mask_hat)
    sum_g = corr(fixed.mask_hat, moving.values_hat)
    sum_g2 = corr(fixed.mask_hat, moving.squares_hat)
    sum_fg = corr(fixed.values_hat, moving.values_hat)

    safe_n = xp.maximum(overlap, 1.0)
    var_f = sum_f2 - sum_f * sum_f / safe_n
    var_g = sum_g2 - sum_g * sum_g / safe_n
    cov = sum_fg - sum_f * sum_g / safe_n

    min_valid = xp.minimum(fixed.valid_count, moving.valid_count)
    min_overlap = xp.maximum(min_overlap_fraction * min_valid, 2.0)
    ok = ((overlap >= min_overlap)
          & (var_f > fixed.flat_tolerance * overlap)
          & (var_g > moving.flat_tolerance * overlap))
    tiny = float(np.finfo(var_f.dtype).tiny)  # 1e-300 is 0 in float32
    # Near-empty shifts multiply two subnormal variances; the product underflows to 0 and is floored.
    with np.errstate(under='ignore'):
        ncc = xp.where(ok, cov / xp.sqrt(xp.maximum(var_f * var_g, tiny)), xp.nan)
    ncc = xp.clip(ncc, -1.0, 1.0)

    # Keep only shifts with any overlap, k in [-(h1-1), h2-1] per axis, laid out so that index
    # (h // 2, w // 2) is k = 0. find_peak reports centre - index, which is -k: the moving origin's
    # position in fixed coordinates.
    ncc = _centre_crop(ncc, fixed.shape, moving.shape, size, xp, centre_k)
    overlap = _centre_crop(overlap, fixed.shape, moving.shape, size, xp, centre_k)
    return ncc, overlap


def _centre_crop(surface, fixed_shape, moving_shape, size, xp, centre_k: tuple[int, int] = (0, 0)):
    """Gather the linear-correlation shifts into an fftshift-style array of shape h1+h2-1, w1+w2-1.

    Index ``(h // 2, w // 2)`` holds shift *centre_k* (default k = 0). Shifts outside the window, or with
    no overlap, are NaN (0 for integer surfaces). A part of a larger image needs its window centred on
    where the part sits (:func:`masked_find_part_offsets_at_maximum`): centred on k = 0, a third's
    window ends exactly at the shift that puts the last third on its own place.
    """
    out_shape = (fixed_shape[-2] + moving_shape[-2] - 1, fixed_shape[-1] + moving_shape[-1] - 1)
    rows = (xp.arange(out_shape[0]) - out_shape[0] // 2 + centre_k[0]) % size[0]
    cols = (xp.arange(out_shape[1]) - out_shape[1] // 2 + centre_k[1]) % size[1]
    k_lo = (-(fixed_shape[-2] - 1), -(fixed_shape[-1] - 1))
    k_hi = (moving_shape[-2] - 1, moving_shape[-1] - 1)
    row_k = xp.arange(out_shape[0]) - out_shape[0] // 2 + centre_k[0]
    col_k = xp.arange(out_shape[1]) - out_shape[1] // 2 + centre_k[1]
    gathered = surface[..., rows[:, None], cols[None, :]]
    in_range = (((row_k >= k_lo[0]) & (row_k <= k_hi[0]))[:, None]
                & ((col_k >= k_lo[1]) & (col_k <= k_hi[1]))[None, :])
    fill = xp.nan if np.issubdtype(surface.dtype, np.floating) else 0
    return xp.where(in_range, gathered, fill)


class MaskedOffsetResult(NamedTuple):
    record: nornir_imageregistration.AlignmentRecord
    ncc: float  # raw masked NCC at the peak sample, NaN when there is no valid shift
    overlap: int  # valid pixels in the overlap at the peak sample


def significance_surface(ncc, overlap, xp):
    """Fisher z of each shift's NCC scaled by sqrt(overlap): how far the match stands above chance.

    Raw NCC over a small overlap has a wide null distribution, so its maximum over all shifts drifts
    to the smallest allowed overlaps (on RC3 294-296, Space peaks landed ~110 px out at ~55% overlap
    on points whose true offset was ~0). ``atanh(r) * sqrt(n)`` is proportional to the z-score of r
    against r = 0 for any fixed correlation length, so its argmax prefers the match that is least
    likely by chance; the per-image correlation length is a constant factor and does not move the
    argmax. Invalid shifts are NaN.
    """
    r = xp.clip(ncc, -0.999999, 0.999999)
    return xp.arctanh(r) * xp.sqrt(xp.maximum(overlap, 0.0))


def surface_for_peak_finding(score, xp):
    """Scale a significance surface to [0, 1] for find_peak; invalid and negative shifts become 0.

    Only valid shifts are eligible. ``weight`` (peak / mean) and ``peak_ratio`` (peak / second peak)
    are then ratios of significance.
    """
    valid = xp.isfinite(score)
    positive = xp.where(valid, xp.maximum(score, 0.0), 0.0)
    top = float(positive.max()) if positive.size else 0.0
    if top <= 0.0:
        return positive, valid & (positive > 0)
    return positive / top, valid


def masked_find_offset(fixed: NDArray, fixed_mask: NDArray[np.bool_] | None,
                       moving: NDArray, moving_mask: NDArray[np.bool_] | None,
                       *,
                       bandpass_sigmas: tuple[float, float] | None = None,
                       min_overlap_fraction: float = DEFAULT_MIN_OVERLAP_FRACTION,
                       ) -> MaskedOffsetResult:
    """Masked counterpart of :func:`phasecorrelation.find_offset` for one ``(h, w)`` pair.

    Band-passes both images on their valid pixels, computes the masked NCC surface and finds the peak
    of its significance (:func:`significance_surface`) with the same :func:`find_peak`. The returned
    peak is the centre-to-centre offset of *moving* over *fixed*, as from ``find_offset``; ``ncc`` is
    the raw masked NCC at that shift.
    """
    xp = cp.get_array_module(fixed)
    if bandpass_sigmas is None:
        bandpass_sigmas = default_bandpass_sigmas(fixed.shape)
    f, f_valid = masked_bandpass(fixed, fixed_mask, *bandpass_sigmas)
    g, g_valid = masked_bandpass(moving, moving_mask, *bandpass_sigmas)
    ncc, overlap = masked_ncc_surface(f, f_valid, g, g_valid, min_overlap_fraction)
    return _offset_from_surface(ncc, overlap, fixed.shape, moving.shape, xp)


def _offset_from_surface(ncc: NDArray, overlap: NDArray, fixed_shape: tuple[int, ...],
                         moving_shape: tuple[int, ...], xp) -> MaskedOffsetResult:
    """Peak of a masked NCC surface's significance, as the centre-to-centre offset of moving over fixed."""
    surface, eligible = surface_for_peak_finding(significance_surface(ncc, overlap, xp), xp)

    if not bool(eligible.any()):
        record = nornir_imageregistration.AlignmentRecord(peak=(0.0, 0.0), weight=0.0, peak_ratio=0.0)
        return MaskedOffsetResult(record, float('nan'), 0)

    peak = find_peak(surface, eligible, allow_in_place=False)
    origin = np.asarray(peak.scaled_offset, dtype=np.float64)
    offset = origin + (np.asarray(moving_shape[-2:], dtype=np.float64)
                       - np.asarray(fixed_shape[-2:], dtype=np.float64)) / 2.0

    centre = np.asarray(surface.shape, dtype=np.int64) // 2
    row, col = (int(v) for v in np.clip(np.rint(centre - origin), 0, np.asarray(surface.shape) - 1))
    peak_ncc = float(ncc[row, col])
    peak_overlap = int(float(overlap[row, col]))

    record = nornir_imageregistration.AlignmentRecord(
        peak=offset, weight=peak.peak_strength, peak_ratio=float(peak.peak_ratio))
    return MaskedOffsetResult(record, peak_ncc, peak_overlap)


def masked_find_offset_at_maximum(fixed: NDArray, fixed_mask: NDArray[np.bool_] | None,
                                  moving: NDArray, moving_mask: NDArray[np.bool_] | None,
                                  *,
                                  bandpass_sigmas: tuple[float, float] | None = None,
                                  min_overlap_fraction: float = DEFAULT_MIN_OVERLAP_FRACTION,
                                  ) -> MaskedOffsetResult:
    """:func:`masked_find_offset` with the peak at the significance maximum, as the batched path finds it.

    Same surfaces; the peak is the argmax refined by a 3 x 3 centroid (:func:`batched_find_peak`, as in
    :func:`masked_find_offset_batched`), not the centre of mass of ``find_peak``'s thresholded component.
    On the broad significance lobe of a narrow overlap strip that centre of mass sits off the maximum,
    and the NCC read there falls off with the band-passed texture's few-pixel correlation length:
    RC3-v2 1506 pair 107-108 read 0.225 at the centre of mass, 9 px from a maximum of 0.553, and was
    dropped. Mosaic translate judges a pair by this NCC, so it uses this finder. Accepts NumPy or CuPy.
    """
    if bandpass_sigmas is None:
        bandpass_sigmas = default_bandpass_sigmas(fixed.shape)
    f, f_valid = masked_bandpass(fixed, fixed_mask, *bandpass_sigmas)
    g, g_valid = masked_bandpass(moving, moving_mask, *bandpass_sigmas)
    ncc, overlap = masked_ncc_surface(f, f_valid, g, g_valid, min_overlap_fraction)
    return offset_at_maximum(ncc, overlap, fixed.shape, moving.shape)


def masked_find_part_offsets_at_maximum(fixed: NDArray, fixed_valid: NDArray[np.bool_],
                                        moving: NDArray, moving_valid: NDArray[np.bool_],
                                        parts: list[tuple[int, int]], axis: int,
                                        min_overlap_fractions: list[float]) -> list[MaskedOffsetResult]:
    """:func:`masked_find_offset_at_maximum` of parts of *fixed* against the whole of *moving*.

    Each part is the slice ``[lo, hi)`` of *fixed* along *axis*. Both images must already be band-passed
    (:func:`masked_bandpass`), so a part's pixels are exactly the whole image's. Each peak is converted
    to the whole of *fixed*: it is the offset of *moving*'s centre from *fixed*'s centre, as the whole
    image's peak, so a part that agrees with the whole gives the same offset. The moving side's spectra
    are computed once for all parts. Accepts NumPy or CuPy; ops follow ``cp.get_array_module``.
    """
    xp = cp.get_array_module(fixed)
    dtype = _working_dtype(fixed, moving)
    longest = max(hi - lo for lo, hi in parts)
    part_shape = list(fixed.shape)
    part_shape[axis] = longest
    size = _correlation_size(tuple(part_shape), moving.shape)
    moving_side = _SideSpectra.create(moving, moving_valid, size, dtype)
    results = []
    for (lo, hi), min_overlap_fraction in zip(parts, min_overlap_fractions):
        index = [slice(None), slice(None)]
        index[axis] = slice(lo, hi)
        part, part_valid = fixed[tuple(index)], fixed_valid[tuple(index)]
        fixed_side = _SideSpectra.create(part, part_valid, size, dtype)
        # Centre the search on the shift that puts the part where it sits in the whole image (k = lo),
        # as the whole image's search is centred on k = 0.
        centre_k = [0, 0]
        centre_k[axis] = lo
        ncc, overlap = _ncc_from_spectra(fixed_side, moving_side, size, min_overlap_fraction, xp,
                                         centre_k=(centre_k[0], centre_k[1]))
        result = offset_at_maximum(ncc, overlap, part.shape, moving.shape)
        if result.overlap > 0:
            # offset_at_maximum reads the peak as if the window were centred on k = 0, so it is lo too
            # large along *axis*; and the part's centre sits (lo + hi) / 2 - n / 2 from the whole image's
            # centre. Together: (hi - lo) / 2 - n / 2.
            shift = np.zeros(2, dtype=np.float64)
            shift[axis] = (hi - lo) / 2.0 - fixed.shape[axis] / 2.0
            record = nornir_imageregistration.AlignmentRecord(
                peak=np.asarray(result.record.peak, dtype=np.float64) + shift, weight=result.record.weight,
                peak_ratio=result.record.peak_ratio)
            result = MaskedOffsetResult(record, result.ncc, result.overlap)
        results.append(result)
    return results


def offset_at_maximum(ncc: NDArray, overlap: NDArray, fixed_shape: tuple[int, ...],
                       moving_shape: tuple[int, ...]) -> MaskedOffsetResult:
    """Significance maximum of a masked NCC surface (3 x 3 centroid), as the centre-to-centre offset.

    The second half of :func:`masked_find_offset_at_maximum`, for callers that band-pass and build the
    surface themselves. Accepts NumPy or CuPy.
    """
    xp = cp.get_array_module(ncc)
    surface, eligible = surface_for_peak_finding(significance_surface(ncc, overlap, xp), xp)
    if not bool(eligible.any()):
        record = nornir_imageregistration.AlignmentRecord(peak=(0.0, 0.0), weight=0.0, peak_ratio=0.0)
        return MaskedOffsetResult(record, float('nan'), 0)

    peaks, weights, peak_ratios = batched_find_peak(surface[None], eligible[None], centroid_radius=1,
                                                    peak_ratio_exclusion_radius=DEFAULT_PEAK_RATIO_EXCLUSION_RADIUS)
    origin = np.asarray(nornir_imageregistration.EnsureNumpyArray(peaks[0]), dtype=np.float64)
    offset = origin + (np.asarray(moving_shape[-2:], dtype=np.float64)
                       - np.asarray(fixed_shape[-2:], dtype=np.float64)) / 2.0

    centre = np.asarray(surface.shape, dtype=np.int64) // 2
    row, col = (int(v) for v in np.clip(np.rint(centre - origin), 0, np.asarray(surface.shape) - 1))
    def host(value) -> float:
        return float(value.get()) if hasattr(value, 'get') else float(value)

    record = nornir_imageregistration.AlignmentRecord(
        peak=offset, weight=host(weights[0]), peak_ratio=host(peak_ratios[0]))
    return MaskedOffsetResult(record, host(ncc[row, col]), int(host(overlap[row, col])))



class BatchedMaskedOffsets(NamedTuple):
    """Per-pair results of :func:`masked_find_offset_batched`, all on the input array module."""
    peaks: NDArray  # (N, 2) centre-to-centre offsets (dy, dx); 0 where the pair has no valid shift
    weights: NDArray  # (N,) peak / mean of the [0, 1] significance surface; 0 = no valid shift
    peak_ratios: NDArray  # (N,) peak / second peak outside the exclusion radius
    ncc: NDArray  # (N,) raw masked NCC at the peak sample; NaN where the pair has no valid shift


def masked_find_offset_batched(fixed: NDArray, fixed_mask: NDArray[np.bool_] | None,
                               moving: NDArray, moving_mask: NDArray[np.bool_] | None,
                               *,
                               bandpass_sigmas: tuple[float, float] | None = None,
                               min_overlap_fraction: float = DEFAULT_MIN_OVERLAP_FRACTION,
                               centroid_radius: int = 1,
                               peak_ratio_exclusion_radius: int | None = None,
                               ) -> BatchedMaskedOffsets:
    """:func:`masked_find_offset` over ``(N, h, w)`` stacks, with the batched peak finder.

    The surfaces are the serial ones (same band-pass, masked NCC and significance); only the peak
    refinement differs, as between ``find_offset`` and ``batched_find_offset``: a centroid window
    instead of a connected component (see ``batched_find_peak``). Accepts NumPy or CuPy.
    """
    xp = cp.get_array_module(fixed)
    if fixed.ndim != 3 or moving.ndim != 3:
        raise ValueError("fixed and moving must be (N, h, w) stacks")
    if bandpass_sigmas is None:
        bandpass_sigmas = default_bandpass_sigmas(fixed.shape)
    if peak_ratio_exclusion_radius is None:
        peak_ratio_exclusion_radius = DEFAULT_PEAK_RATIO_EXCLUSION_RADIUS
    f, f_valid = masked_bandpass(fixed, fixed_mask, *bandpass_sigmas)
    g, g_valid = masked_bandpass(moving, moving_mask, *bandpass_sigmas)
    ncc, overlap = masked_ncc_surface(f, f_valid, g, g_valid, min_overlap_fraction)

    score = significance_surface(ncc, overlap, xp)
    valid = xp.isfinite(score)
    positive = xp.where(valid, xp.maximum(score, 0.0), 0.0)
    top = positive.max(axis=(-2, -1), keepdims=True)
    has_peak = top > 0
    surface = positive / xp.where(has_peak, top, 1.0)
    eligible = valid & has_peak

    peaks, weights, peak_ratios = batched_find_peak(
        surface, eligible, centroid_radius=centroid_radius,
        peak_ratio_exclusion_radius=int(peak_ratio_exclusion_radius))
    found = has_peak.reshape(-1)
    zero = xp.asarray(0.0, dtype=weights.dtype)
    weights = xp.where(found, weights, zero)
    peak_ratios = xp.where(found, peak_ratios, zero)
    peaks = xp.where(found[:, None], peaks, xp.asarray(0.0, dtype=peaks.dtype))

    n, h, w = surface.shape
    centre = xp.asarray((h // 2, w // 2), dtype=peaks.dtype)
    sample = xp.rint(centre[None, :] - peaks).astype(xp.int64)
    rows = xp.clip(sample[:, 0], 0, h - 1)
    cols = xp.clip(sample[:, 1], 0, w - 1)
    peak_ncc = xp.where(found, ncc[xp.arange(n), rows, cols], xp.nan)

    size_shift = xp.asarray(
        (np.asarray(moving.shape[-2:], dtype=np.float64) - np.asarray(fixed.shape[-2:], dtype=np.float64)) / 2.0,
        dtype=peaks.dtype)
    peaks = xp.where(found[:, None], peaks + size_shift[None, :], peaks)
    return BatchedMaskedOffsets(peaks, weights, peak_ratios, peak_ncc)


_chunk_pool: ThreadPoolExecutor | None = None


def masked_find_offset_chunked(fixed: NDArray, fixed_mask: NDArray[np.bool_],
                               moving: NDArray, moving_mask: NDArray[np.bool_],
                               *,
                               max_chunk: int,
                               peak_ratio_exclusion_radius: int | None = None,
                               ) -> BatchedMaskedOffsets:
    """:func:`masked_find_offset_batched` over a large stack in chunks of at most *max_chunk* pairs.

    *max_chunk* bounds the FFT workspace (the caller's memory budget). On NumPy the chunks are also
    split so every one of ``_FILTER_THREADS`` threads gets work: the element-wise NCC terms run on
    one core otherwise, and 256 cells of 128 px took 2.3 s in one call against 0.85 s in 8 threads
    (workstation, 32 cores). CuPy runs the chunks in order on the device.
    """
    global _chunk_pool
    xp = cp.get_array_module(fixed)
    n = int(fixed.shape[0])
    chunk = max(1, int(max_chunk))
    if xp is np and _FILTER_THREADS > 1:
        chunk = max(1, min(chunk, -(-n // _FILTER_THREADS)))
    bounds = list(range(0, n, chunk)) + [n]

    def run(i: int) -> BatchedMaskedOffsets:
        lo, hi = bounds[i], bounds[i + 1]
        return masked_find_offset_batched(fixed[lo:hi], fixed_mask[lo:hi], moving[lo:hi], moving_mask[lo:hi],
                                          peak_ratio_exclusion_radius=peak_ratio_exclusion_radius)

    count = len(bounds) - 1
    if count == 1:
        return run(0)
    if xp is np and _FILTER_THREADS > 1:
        with _filter_pool_lock:
            if _chunk_pool is None:
                # Separate from the filter pool: a chunk waits on its own filter tasks.
                _chunk_pool = ThreadPoolExecutor(max_workers=_FILTER_THREADS, thread_name_prefix='masked-ncc')
        parts = list(_chunk_pool.map(run, range(count)))
    else:
        parts = [run(i) for i in range(count)]
    return BatchedMaskedOffsets(*(xp.concatenate([getattr(p, f) for p in parts], axis=0)
                                  for f in BatchedMaskedOffsets._fields))

class MaskedNccSweep:
    """Masked NCC of one band-passed fixed image against many moving images of bounded size.

    StosBrute scores the same target against the source at every candidate angle and scale. The FFT
    size is fixed by *max_moving_shape*, so the fixed image's three spectra are computed once and each
    moving image costs three forward and six inverse FFTs. Both inputs must already be band-passed
    (:func:`masked_bandpass`); masks are True where valid. NumPy or CuPy, following *fixed*.

    *dtype* float32 halves memory and, on consumer GPUs, is many times faster than float64. The
    variances are differences of sums, so float32 is safe only on band-passed (near zero-mean) input;
    ``tests/test_masked_correlation.py`` checks the peak against the float64 surface.
    """

    def __init__(self, fixed: NDArray, fixed_valid: NDArray[np.bool_], max_moving_shape: tuple[int, int],
                 min_overlap_fraction: float = DEFAULT_MIN_OVERLAP_FRACTION, dtype=np.float32) -> None:
        self._xp = cp.get_array_module(fixed)
        self._dtype = dtype
        self._min_overlap_fraction = float(min_overlap_fraction)
        self._max_moving_shape = (int(max_moving_shape[0]), int(max_moving_shape[1]))
        self._size = _correlation_size(fixed.shape, self._max_moving_shape)
        self._fixed = _SideSpectra.create(fixed, fixed_valid, self._size, dtype)

    def find_offset(self, moving: NDArray, moving_valid: NDArray[np.bool_]) -> MaskedOffsetResult:
        """Offset of *moving* over the fixed image, as :func:`masked_find_offset` returns it."""
        if moving.shape[-2] > self._max_moving_shape[0] or moving.shape[-1] > self._max_moving_shape[1]:
            raise ValueError(f"moving image {moving.shape} is larger than the sweep's {self._max_moving_shape}")
        moving_side = _SideSpectra.create(moving, moving_valid, self._size, self._dtype)
        ncc, overlap = _ncc_from_spectra(self._fixed, moving_side, self._size, self._min_overlap_fraction, self._xp)
        return _offset_from_surface(ncc, overlap, self._fixed.shape, tuple(moving.shape), self._xp)
