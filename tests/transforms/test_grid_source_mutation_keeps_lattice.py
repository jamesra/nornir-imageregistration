"""Grid transforms must keep their source lattice in step with Scale and ScaleWarped.

The forward interpolator and ``assemble.transform_for_host_assembly`` (used by ``TransformImage``) read the
source-space lattice from the transform's ``ITKGridDivision``. Both methods moved the control points but left
the lattice where it was, so a grid ``.stos`` computed at downsample 16 and scaled with ``Scale(2)`` warped
downsample-8 images to the wrong size, and the forward transform disagreed with the inverse.
(TranslateWarped on a grid raises by design, so it is not tested here.)
"""

from __future__ import annotations

import nornir_imageregistration
import numpy as np
import pytest
from nornir_imageregistration import assemble
from nornir_imageregistration.grid_subdivision import ITKGridDivision
from nornir_imageregistration.transforms.gridtransform import (
    GridTransform,
    GridTransform_GPU,
    GridTransform_GPUComponent,
)
from nornir_imageregistration.transforms.gridwithrbffallback import (
    GridWithRBFFallback,
    GridWithRBFFallback_GPUComponent,
)

# The GPU classes pack their control points on the device; skip them on hosts without one.
_NEEDS_DEVICE = pytest.mark.skipif(not nornir_imageregistration.HasCudaDevice(), reason='needs a CUDA device')
GRID_CLASSES = [GridTransform,
                pytest.param(GridTransform_GPUComponent, marks=_NEEDS_DEVICE),
                pytest.param(GridTransform_GPU, marks=_NEEDS_DEVICE),
                GridWithRBFFallback,
                pytest.param(GridWithRBFFallback_GPUComponent, marks=_NEEDS_DEVICE)]

# Source points well inside the 200x300 lattice, so neither space falls back to the RBF.
SOURCE_POINTS = np.array([[40.0, 60.0], [100.0, 150.0], [150.0, 230.0]])


def _grid() -> ITKGridDivision:
    """A 5x5 lattice over a 200x300 source mapped by a rotation and offset (not the identity)."""
    rigid = nornir_imageregistration.transforms.Rigid(target_offset=(12.0, -7.0),
                                                      source_rotation_center=(100.0, 150.0),
                                                      angle=0.1)
    return ITKGridDivision(source_shape=(200, 300), cell_size=(64, 64), grid_dims=(5, 5), transform=rigid)


def _host(array) -> np.ndarray:
    return np.asarray(nornir_imageregistration.EnsureNumpyArray(array), dtype=np.float64)


def _check(reference, mutated, source_to_mutated, target_to_mutated) -> None:
    """``mutated`` must map ``source_to_mutated(p)`` where ``reference`` maps ``p``, both ways and on the host."""
    target = _host(reference.Transform(SOURCE_POINTS))
    np.testing.assert_allclose(_host(mutated.Transform(source_to_mutated(SOURCE_POINTS))),
                               target_to_mutated(target), atol=1e-3)
    np.testing.assert_allclose(_host(mutated.InverseTransform(target_to_mutated(target))),
                               source_to_mutated(SOURCE_POINTS), atol=1e-3)
    host = assemble.transform_for_host_assembly(mutated)
    np.testing.assert_allclose(_host(host.InverseTransform(target_to_mutated(target))),
                               source_to_mutated(SOURCE_POINTS), atol=1e-3)
    np.testing.assert_allclose(_host(host.Transform(source_to_mutated(SOURCE_POINTS))),
                               target_to_mutated(target), atol=1e-3)


@pytest.mark.parametrize('grid_class', GRID_CLASSES, ids=lambda c: c.__name__)
def test_scale(grid_class) -> None:
    mutated = grid_class(_grid())
    mutated.Scale(2.0)
    _check(grid_class(_grid()), mutated, lambda p: p * 2.0, lambda p: p * 2.0)


@pytest.mark.parametrize('grid_class', GRID_CLASSES, ids=lambda c: c.__name__)
def test_scale_warped(grid_class) -> None:
    mutated = grid_class(_grid())
    mutated.ScaleWarped(0.5)
    _check(grid_class(_grid()), mutated, lambda p: p * 0.5, lambda p: p)


@_NEEDS_DEVICE
def test_scaled_grid_warps_image_like_unscaled_grid() -> None:
    """End to end: a grid scaled by 2 warps a 2x image to 2x the unscaled warp.

    Uses the GPU component, the class ``LoadTransform`` returns for a grid .stos when CuPy is active; TransformImage
    rebuilds it on the host from its lattice.
    """
    rng = np.random.default_rng(3)
    small = rng.random((100, 150)).astype(np.float32)
    large = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)

    def small_grid() -> GridWithRBFFallback_GPUComponent:
        rigid = nornir_imageregistration.transforms.Rigid(target_offset=(6.0, -3.0),
                                                          source_rotation_center=(50.0, 75.0), angle=0.1)
        return GridWithRBFFallback_GPUComponent(
            ITKGridDivision(source_shape=(100, 150), cell_size=(32, 32), grid_dims=(5, 5), transform=rigid))

    grid_small = small_grid()
    grid_large = small_grid()
    grid_large.Scale(2.0)

    warped_small = _host(assemble.TransformImage(grid_small, np.asarray((100, 150)), small, CropUndefined=False,
                                                 enforce_background_cval=0))
    warped_large = _host(assemble.TransformImage(grid_large, np.asarray((200, 300)), large, CropUndefined=False,
                                                 enforce_background_cval=0))
    reduced = warped_large.reshape(100, 2, 150, 2).mean(axis=(1, 3))
    inner = (slice(15, 85), slice(20, 130))
    corr = np.corrcoef(reduced[inner].ravel(), warped_small[inner].ravel())[0, 1]
    assert corr > 0.9, f"scaled warp does not match the unscaled warp (r={corr:.3f})"
