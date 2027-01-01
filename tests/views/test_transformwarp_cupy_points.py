"""TransformWarpView.GenerateWarpImage hands NumPy points to matplotlib even when the transform holds CuPy points.

The GPU mesh transform (``MeshWithRBFFallback_GPUComponent``) keeps its control points on the device, and
``tripcolor`` refused them ("Implicit conversion to a NumPy array is not allowed"), which failed the
CalculateStosGroupWarpMetrics stage of TestIDocBuild.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import nornir_imageregistration
from nornir_imageregistration.views.transformwarp import TransformWarpView

_POINT_PAIRS = np.array([[0, 0, 0, 0], [0, 100, 0, 100], [100, 0, 100, 0], [100, 100, 100, 100],
                         [50, 52, 50, 50], [20, 70, 22, 71]], dtype=np.float64)


def _render(transform, tmp_path, render_to_source: bool) -> str:
    out = os.path.join(str(tmp_path), f'warp_{render_to_source}.png')
    TransformWarpView(transform).GenerateWarpImage(RenderToSourceSpace=render_to_source, outputfullpath=out)
    return out


@pytest.mark.parametrize('render_to_source', [True, False])
def test_warp_image_numpy_mesh(tmp_path, render_to_source: bool):
    transform = nornir_imageregistration.transforms.MeshWithRBFFallback(_POINT_PAIRS)
    assert os.path.getsize(_render(transform, tmp_path, render_to_source)) > 0


@pytest.mark.parametrize('render_to_source', [True, False])
def test_warp_image_cupy_mesh(tmp_path, render_to_source: bool):
    if not nornir_imageregistration.HasCudaDevice():
        pytest.skip('needs a CUDA device')
    import cupy as cp

    transform = nornir_imageregistration.transforms.MeshWithRBFFallback_GPUComponent(_POINT_PAIRS)
    points = transform.SourcePoints if render_to_source else transform.TargetPoints
    assert isinstance(points, cp.ndarray), 'precondition: the GPU transform holds CuPy points'
    assert os.path.getsize(_render(transform, tmp_path, render_to_source)) > 0
