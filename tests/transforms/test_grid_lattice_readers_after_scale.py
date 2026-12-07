"""Readers of a grid transform's ``grid`` must see the lattice and targets the transform uses.

Follow-ups to ``test_grid_source_mutation_keeps_lattice.py``:

- ``transform.grid.TargetPoints`` must follow the transform's target points after Scale, ScaleFixed,
  TranslateFixed, RotateTargetPoints and target edits; ``snapshot_transform_for_preview`` (Pyre's refine preview)
  rebuilds the transform from that grid.
- Code that rebuilds a grid on the same lattice (``_control_points_from_blended_targets``, ``AddTransforms``,
  the refine-grid lattice check, ``.stos`` save and load, the host copy for assembly) must keep a non-integer
  scaled source shape instead of truncating it.
- ``NearestSourcePoint`` must search the scaled lattice.
"""

from __future__ import annotations

import nornir_imageregistration
import numpy as np
import pytest
from nornir_imageregistration import assemble
from nornir_imageregistration.grid_subdivision import ITKGridDivision
from nornir_imageregistration.local_distortion_correction import (
    _grid_transform_matches_lattice,
)
from nornir_imageregistration.refine_shared.progress import (
    snapshot_transform_for_preview,
)
from nornir_imageregistration.transforms import addition, factory
from nornir_imageregistration.transforms.gridtransform import (
    GridTransform,
    GridTransform_GPU,
    GridTransform_GPUComponent,
)
from nornir_imageregistration.transforms.gridwithrbffallback import (
    GridWithRBFFallback,
    GridWithRBFFallback_GPUComponent,
)
from nornir_imageregistration.transforms.utils import (
    _control_points_from_blended_targets,
)

# The GPU classes pack their control points on the device; skip them on hosts without one.
_NEEDS_DEVICE = pytest.mark.skipif(not nornir_imageregistration.HasCudaDevice(), reason='needs a CUDA device')
GRID_CLASSES = [GridTransform,
                pytest.param(GridTransform_GPUComponent, marks=_NEEDS_DEVICE),
                pytest.param(GridTransform_GPU, marks=_NEEDS_DEVICE),
                GridWithRBFFallback,
                pytest.param(GridWithRBFFallback_GPUComponent, marks=_NEEDS_DEVICE)]
# Classes snapshot_transform_for_preview can rebuild (GridTransform_GPU has no NearestSourcePoint and is not
# previewed, but its grid must still follow its targets).
TARGET_EDIT_CLASSES = [GridTransform,
                       pytest.param(GridTransform_GPUComponent, marks=_NEEDS_DEVICE),
                       GridWithRBFFallback,
                       pytest.param(GridWithRBFFallback_GPUComponent, marks=_NEEDS_DEVICE)]

# Inside the 201x301 lattice, so neither space falls back to the RBF.
SOURCE_POINTS = np.array([[40.0, 60.0], [100.0, 150.0], [150.0, 230.0]])


def _grid(source_shape=(201, 301)) -> ITKGridDivision:
    """A 5x5 lattice over an odd-sized source, mapped by a rotation and offset."""
    rigid = nornir_imageregistration.transforms.Rigid(target_offset=(12.0, -7.0),
                                                      source_rotation_center=(100.0, 150.0),
                                                      angle=0.1)
    return ITKGridDivision(source_shape=source_shape, cell_size=(64, 64), grid_dims=(5, 5), transform=rigid)


def _host(array) -> np.ndarray:
    return np.asarray(nornir_imageregistration.EnsureNumpyArray(array), dtype=np.float64)


def _assert_grid_matches_transform(transform) -> None:
    """``transform.grid`` holds the transform's own source and target points."""
    np.testing.assert_array_equal(_host(transform.grid.SourcePoints), _host(transform.SourcePoints))
    np.testing.assert_array_equal(_host(transform.grid.TargetPoints), _host(transform.TargetPoints))


def _assert_same_mapping(expected, actual, source_points) -> None:
    """``actual`` maps like ``expected`` forward and inverse (a moved target point makes them not exact inverses)."""
    target = _host(expected.Transform(source_points))
    np.testing.assert_allclose(_host(actual.Transform(source_points)), target, atol=1e-3)
    np.testing.assert_allclose(_host(actual.InverseTransform(target)), _host(expected.InverseTransform(target)),
                               atol=1e-3)


# Item 1: grid.TargetPoints and the preview snapshot ------------------------------------------------------------

@pytest.mark.parametrize('grid_class', GRID_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize('mutate', [
    pytest.param(lambda t: t.Scale(2.0), id='Scale'),
    pytest.param(lambda t: t.ScaleWarped(2.0), id='ScaleWarped'),
    pytest.param(lambda t: t.ScaleFixed(2.0), id='ScaleFixed'),
    pytest.param(lambda t: t.TranslateFixed(np.array([5.0, -3.0])), id='TranslateFixed'),
    pytest.param(lambda t: t.RotateTargetPoints(0.05, np.array([100.0, 150.0])), id='RotateTargetPoints'),
])
def test_grid_follows_transform(grid_class, mutate) -> None:
    transform = grid_class(_grid())
    mutate(transform)
    _assert_grid_matches_transform(transform)


@pytest.mark.parametrize('grid_class', TARGET_EDIT_CLASSES, ids=lambda c: c.__name__)
def test_grid_follows_target_edit(grid_class) -> None:
    transform = grid_class(_grid())
    target = _host(transform.TargetPoints)[6] + np.array([3.0, -4.0])
    transform.UpdateTargetPointsByIndex(6, target)
    _assert_grid_matches_transform(transform)


def test_unchanged_grid_is_not_copied() -> None:
    """A transform that only scaled its source keeps target points that already match (no copy, no dtype change)."""
    grid = _grid()
    transform = GridTransform(grid)
    assert transform.grid is grid
    transform.ScaleWarped(2.0)
    assert transform.grid.TargetPoints is grid.TargetPoints


@pytest.mark.parametrize('grid_class', TARGET_EDIT_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize('scale_method', ['Scale', 'ScaleWarped'])
def test_preview_snapshot_after_scale(grid_class, scale_method) -> None:
    transform = grid_class(_grid())
    getattr(transform, scale_method)(2.0)
    snapshot = snapshot_transform_for_preview(transform)
    assert snapshot is not None and snapshot is not transform
    _assert_same_mapping(transform, snapshot, SOURCE_POINTS * 2.0)


@pytest.mark.parametrize('grid_class', TARGET_EDIT_CLASSES, ids=lambda c: c.__name__)
def test_preview_snapshot_keeps_target_edit(grid_class) -> None:
    transform = grid_class(_grid())
    target = _host(transform.TargetPoints)[12] + np.array([3.0, -4.0])
    transform.UpdateTargetPointsByIndex(12, target)
    snapshot = snapshot_transform_for_preview(transform)
    np.testing.assert_array_equal(_host(snapshot.TargetPoints), _host(transform.TargetPoints))
    _assert_same_mapping(transform, snapshot, SOURCE_POINTS)


# Item 2: rebuilding on the same lattice keeps a non-integer scaled shape ----------------------------------------

@pytest.mark.parametrize('grid_class', [GridWithRBFFallback,
                                        pytest.param(GridWithRBFFallback_GPUComponent, marks=_NEEDS_DEVICE)],
                         ids=lambda c: c.__name__)
def test_blended_targets_keep_scaled_lattice(grid_class) -> None:
    transform = grid_class(_grid())
    transform.Scale(0.5)
    rebuilt = _control_points_from_blended_targets(transform, transform.TargetPoints)
    np.testing.assert_array_equal(_host(rebuilt.SourcePoints), _host(transform.SourcePoints))
    _assert_same_mapping(transform, rebuilt, SOURCE_POINTS * 0.5)


def test_add_grid_transforms_keeps_scaled_lattice() -> None:
    a_to_b = GridWithRBFFallback(_grid())
    a_to_b.Scale(0.5)
    b_to_c = nornir_imageregistration.transforms.RigidTranslation(target_offset=(4.0, 9.0),
                                                                   source_rotation_center=(0.0, 0.0))
    a_to_c = addition.AddTransforms(b_to_c, a_to_b)
    np.testing.assert_array_equal(_host(a_to_c.SourcePoints), _host(a_to_b.SourcePoints))
    source = SOURCE_POINTS * 0.5
    np.testing.assert_allclose(_host(a_to_c.Transform(source)), _host(b_to_c.Transform(a_to_b.Transform(source))),
                               atol=1e-3)


def test_add_rigid_to_scaled_grid_keeps_lattice() -> None:
    b_to_c = GridWithRBFFallback(_grid())
    b_to_c.Scale(0.5)
    a_to_b = nornir_imageregistration.transforms.RigidTranslation(target_offset=(0.0, 0.0),
                                                                   source_rotation_center=(0.0, 0.0))
    a_to_c = addition.AddTransforms(b_to_c, a_to_b)
    np.testing.assert_array_equal(_host(a_to_c.SourcePoints), _host(b_to_c.SourcePoints))
    _assert_same_mapping(b_to_c, a_to_c, SOURCE_POINTS * 0.5)


def test_lattice_check_does_not_truncate_scaled_shape() -> None:
    transform = GridWithRBFFallback(_grid())
    transform.Scale(0.5)  # source_shape (100.5, 150.5)
    assert not _grid_transform_matches_lattice(transform, (5, 5), (64, 64), np.array([100, 150]))
    unscaled = GridWithRBFFallback(_grid())
    assert _grid_transform_matches_lattice(unscaled, (5, 5), (64, 64), np.array([201, 301]))


@pytest.mark.parametrize('scalar', [0.5, 1.0 / 3.0])
def test_stos_round_trip_keeps_scaled_lattice(scalar) -> None:
    transform = GridWithRBFFallback(_grid())
    transform.Scale(scalar)
    reloaded = factory.LoadTransform(transform.ToITKString(), pixelSpacing=1)
    np.testing.assert_allclose(_host(reloaded.SourcePoints), _host(transform.SourcePoints), atol=1e-4)
    _assert_same_mapping(transform, reloaded, SOURCE_POINTS * scalar)


def test_stos_text_of_unscaled_grid_has_integer_size() -> None:
    """Unscaled grids keep writing the integer image size they always wrote."""
    text = GridWithRBFFallback(_grid()).ToITKString()
    assert text.endswith(' 0 0 301 201'), text[-40:]


# Item 4: the host copy reports the same source shape as the CPU class -------------------------------------------

@_NEEDS_DEVICE
def test_host_copy_keeps_scaled_source_shape() -> None:
    gpu = GridWithRBFFallback_GPUComponent(_grid())
    cpu = GridWithRBFFallback(_grid())
    gpu.Scale(0.5)
    cpu.Scale(0.5)
    host = assemble.transform_for_host_assembly(gpu)
    np.testing.assert_array_equal(_host(host.grid.source_shape), _host(cpu.grid.source_shape))
    np.testing.assert_array_equal(_host(host.grid.source_shape), [100.5, 150.5])


# Item 5: NearestSourcePoint searches the scaled lattice ----------------------------------------------------------

@pytest.mark.parametrize('grid_class', TARGET_EDIT_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize('scale_method', ['Scale', 'ScaleWarped'])
def test_nearest_source_point_after_scale(grid_class, scale_method) -> None:
    transform = grid_class(_grid(source_shape=(200, 300)))
    transform.NearestSourcePoint(np.array([[0.0, 0.0]]))  # build the KD-tree on the unscaled lattice
    getattr(transform, scale_method)(2.0)
    distance, index = transform.NearestSourcePoint(np.array([[400.0, 600.0]]))
    distance, index = (np.ravel(x.get() if hasattr(x, 'get') else x)[0] for x in (distance, index))
    assert float(distance) == pytest.approx(0.0, abs=1e-6)
    assert int(index) == 24


# A host grid transform over a grid whose targets are on the device ----------------------------------------------

@_NEEDS_DEVICE
@pytest.mark.parametrize('change', ['Scale', 'ScaleFixed', 'TranslateFixed'])
def test_host_grid_transform_with_device_grid_targets_saves_after_a_change(change) -> None:
    """GridTransform keeps host points while its grid's targets can stay on the device (AddTransforms under
    CuPy); reading ``.grid`` after a change must compare across backends instead of raising, and saving must
    work (review of 2ce5402, 2026-12-05)."""
    import cupy
    grid = _grid()
    grid.TargetPoints = cupy.asarray(grid.TargetPoints)
    transform = GridTransform(grid)
    expected = GridTransform(_grid())
    if change == 'TranslateFixed':
        transform.TranslateFixed(np.array([3.0, -2.0]))
        expected.TranslateFixed(np.array([3.0, -2.0]))
    else:
        getattr(transform, change)(2.0)
        getattr(expected, change)(2.0)
    assert transform.ToITKString() == expected.ToITKString()
