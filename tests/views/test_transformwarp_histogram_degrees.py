"""The warp histogram is plotted in degrees, like the warp map's colour bar (71c4e50).

GenerateWarpHistogram bins in radians and warpHistogram_*.xml files store those bins, so the data keeps
radians; WarpHistogramInDegrees converts only the bin positions for the plot axis.
"""

from __future__ import annotations

import numpy as np
import pytest

import nornir_imageregistration
from nornir_imageregistration.views.transformwarp import TransformWarpView


def _warped_view() -> TransformWarpView:
    """A 5x5 grid over 0..100 (Y, X) where one point moves, so the angle deltas are non-zero."""
    coords = np.linspace(0, 100, 5)
    target = np.array([(y, x) for y in coords for x in coords], dtype=np.float64)
    source = target.copy()
    source[12] += (6, 9)
    return TransformWarpView(nornir_imageregistration.transforms.MeshWithRBFFallback(np.hstack([target, source])))


def test_warp_histogram_data_stays_radians() -> None:
    """The stored histogram keeps its radian range, so existing warpHistogram_*.xml files stay comparable."""
    h = _warped_view().GenerateWarpHistogram()
    assert h.MinValue == 0
    assert h.MaxValue == pytest.approx(np.pi / 12.0)


def test_warp_histogram_in_degrees_keeps_counts_and_bins() -> None:
    view = _warped_view()
    h = view.GenerateWarpHistogram()
    degrees = TransformWarpView.WarpHistogramInDegrees(h)

    assert degrees.Bins == h.Bins
    assert degrees.NumSamples == h.NumSamples
    assert degrees.MinValue == pytest.approx(np.degrees(h.MinValue))
    assert degrees.BinWidth == pytest.approx(np.degrees(h.BinWidth))

    # Every vertex's angle delta, in degrees, falls in the same bin as its radian value did.
    for radians in (np.max(a) for a in view.angle_delta):
        assert degrees.MapIntensityToBin(float(np.degrees(radians))) == h.MapIntensityToBin(float(radians))
