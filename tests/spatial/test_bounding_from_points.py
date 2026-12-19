"""Pin ``BoundingPrimitiveFromPoints`` and ``BoundingBoxFromPoints``.

Both build a bounding shape from a point array: 2D points give a ``Rectangle``, 3D points a
``BoundingBox``, each with exactly the per-axis min and max of the points. Inputs that are not
numpy arrays (CuPy arrays) are brought to the host with ``.get()`` first.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import nornir_imageregistration
from nornir_imageregistration import spatial

# Mosaic coordinates reach hundreds of thousands of pixels; include negatives and tiny extents.
_coord = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False, width=64)


def _points(ndim: int):
    return hnp.arrays(np.float64, st.tuples(st.integers(1, 30), st.just(ndim)), elements=_coord)


class _HostOnly:
    """Stand-in for a CuPy array: not an ndarray, copies to the host with ``get()``."""

    def __init__(self, array: np.ndarray):
        self._array = array

    def get(self) -> np.ndarray:
        return self._array


def _expected(points: np.ndarray) -> np.ndarray:
    lo, hi = points.min(axis=0), points.max(axis=0)
    return np.concatenate((lo, hi))


@given(_points(2))
def test_primitive_of_2d_points_is_rectangle_of_their_bounds(points):
    shape = spatial.BoundingPrimitiveFromPoints(points)
    assert type(shape) is spatial.Rectangle
    np.testing.assert_array_equal(shape.ToArray(), _expected(points))


@given(_points(3))
def test_primitive_of_3d_points_is_box_of_their_bounds(points):
    shape = spatial.BoundingPrimitiveFromPoints(points)
    assert type(shape) is spatial.BoundingBox
    np.testing.assert_array_equal(shape.ToArray(), _expected(points))


@given(_points(3))
def test_box_of_3d_points_is_their_bounds(points):
    box = spatial.BoundingBoxFromPoints(points)
    assert type(box) is spatial.BoundingBox
    np.testing.assert_array_equal(box.ToArray(), _expected(points))


@given(_points(2))
def test_box_of_2d_points_raises(points):
    with pytest.raises(ValueError, match="Expected 6 bounding values"):
        spatial.BoundingBoxFromPoints(points)


@pytest.mark.parametrize("builder", [spatial.BoundingPrimitiveFromPoints, spatial.BoundingBoxFromPoints])
def test_non_ndarray_input_goes_through_get(builder):
    points = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, 0.5]])
    np.testing.assert_array_equal(builder(_HostOnly(points)).ToArray(), [-4.0, 2.0, 0.5, 1.0, 5.0, 3.0])


@pytest.mark.parametrize("builder", [spatial.BoundingPrimitiveFromPoints, spatial.BoundingBoxFromPoints])
@pytest.mark.parametrize("ncols", [1, 4])
def test_other_dimensions_raise(builder, ncols):
    with pytest.raises(Exception, match="Unexpected number of dimensions"):
        builder(np.zeros((2, ncols)))


def test_package_namespaces_export_the_same_function():
    """``spatial.__all__`` lists BoundingPrimitiveFromPoints, so the top-level star import re-exports it."""
    assert nornir_imageregistration.BoundingPrimitiveFromPoints is spatial.BoundingPrimitiveFromPoints
