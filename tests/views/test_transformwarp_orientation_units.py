"""TransformWarpView.GenerateWarpImage draws the warp map like the section image, in degrees.

Docs RC (2026-12-06): the colour bar was labelled and scaled in radians although ``-MaxAngle`` takes
degrees, and the map was drawn upside down: points are (Y, X) image coordinates with row 0 at the top,
but the y axis was left pointing up (``invert_yaxis`` was commented out).
"""

from __future__ import annotations

import os

import matplotlib.figure
import numpy as np
import pytest

import nornir_imageregistration
from nornir_imageregistration.views import transformwarp
from nornir_imageregistration.views.transformwarp import TransformWarpView


def _top_warped_transform() -> nornir_imageregistration.transforms.MeshWithRBFFallback:
    """A 5x5 grid over 0..100 (Y, X) where only the point at Y=25, X=50 (upper half of the image) moves."""
    coords = np.linspace(0, 100, 5)
    target = np.array([(y, x) for y in coords for x in coords], dtype=np.float64)
    source = target.copy()
    moved = np.flatnonzero((target[:, 0] == 25) & (target[:, 1] == 50))
    source[moved] += (6, 9)
    return nornir_imageregistration.transforms.MeshWithRBFFallback(np.hstack([target, source]))


@pytest.fixture
def captured_figure(monkeypatch):
    """Keep the figure GenerateWarpImage saves so the test can read its axes."""
    figures: list[matplotlib.figure.Figure] = []
    real_savefig = transformwarp.plt.savefig

    def savefig(*args, **kwargs):
        figures.append(transformwarp.plt.gcf())
        return real_savefig(*args, **kwargs)

    monkeypatch.setattr(transformwarp.plt, 'savefig', savefig)
    yield figures
    for fig in figures:
        transformwarp.plt.close(fig)


def _render(tmp_path, figures, maxAngle: float | None = None):
    view = TransformWarpView(_top_warped_transform())
    out = os.path.join(str(tmp_path), 'warp.png')
    view.GenerateWarpImage(RenderToSourceSpace=False, outputfullpath=out, maxAngle=maxAngle)
    assert os.path.getsize(out) > 0
    (fig,) = figures
    return view, fig


def test_warp_map_has_image_orientation(tmp_path, captured_figure) -> None:
    view, fig = _render(tmp_path, captured_figure)
    ax = fig.axes[0]
    measurement = np.asarray([np.max(a) for a in view.angle_delta])
    hottest_y, hottest_x = view.transform.TargetPoints[int(np.argmax(measurement))]
    assert hottest_y < 50, 'precondition: the warp is in the upper half of the image (small Y)'

    _, display_y = ax.transData.transform((hottest_x, hottest_y))
    bbox = ax.get_window_extent()
    assert display_y > (bbox.y0 + bbox.y1) / 2, 'a small Y (top of the image) was drawn in the lower half'


def test_colour_bar_is_degrees(tmp_path, captured_figure) -> None:
    view, fig = _render(tmp_path, captured_figure)
    tpc = fig.axes[0].collections[0]
    max_degrees = np.degrees(max(np.max(a) for a in view.angle_delta))
    assert tpc.get_clim()[1] == pytest.approx(max_degrees)
    assert np.asarray(tpc.get_array()).max() == pytest.approx(max_degrees)
    assert 'degrees' in fig.axes[1].get_ylabel()


def test_max_angle_is_degrees(tmp_path, captured_figure) -> None:
    _, fig = _render(tmp_path, captured_figure, maxAngle=15)
    assert fig.axes[0].collections[0].get_clim() == pytest.approx((0, 15))
