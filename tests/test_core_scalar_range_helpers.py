"""Pin the pure helpers core.ScalarForMaxDimension, ConstrainedRange and ApproxEqual."""

import unittest

from nornir_imageregistration.core import (
    ApproxEqual,
    ConstrainedRange,
    ScalarForMaxDimension,
)


class TestScalarForMaxDimension(unittest.TestCase):
    """The scalar maps the largest dimension of the shape(s) onto max_dim."""

    def test_single_shape_uses_largest_dimension(self) -> None:
        self.assertEqual(ScalarForMaxDimension(100, (50, 200)), 0.5)

    def test_list_uses_largest_dimension_across_all_shapes(self) -> None:
        self.assertEqual(ScalarForMaxDimension(100, [(50, 20), (10, 400)]), 0.25)

    def test_single_element_list(self) -> None:
        self.assertEqual(ScalarForMaxDimension(64, [(8, 16)]), 4.0)

    def test_max_dim_scales_linearly(self) -> None:
        self.assertEqual(ScalarForMaxDimension(10, (4, 5)), 2.0)
        self.assertEqual(ScalarForMaxDimension(20, (4, 5)), 4.0)


class TestConstrainedRange(unittest.TestCase):
    """The window of count integers starting at start is clamped to [minVal, maxVal)."""

    def test_inside_range(self) -> None:
        self.assertEqual(ConstrainedRange(3, 4, 20), [3, 4, 5, 6])

    def test_start_below_min_begins_at_min(self) -> None:
        self.assertEqual(ConstrainedRange(-2, 5, 20), [0, 1, 2])

    def test_window_is_clipped_not_shifted(self) -> None:
        """The window [start, start + count) is intersected with the bounds; it is not moved to fit."""
        self.assertEqual(ConstrainedRange(3, 4, 20, minVal=5), [5, 6])
        self.assertEqual(ConstrainedRange(1, 4, 20, minVal=5), [])

    def test_end_past_max_is_cut_at_max(self) -> None:
        self.assertEqual(ConstrainedRange(8, 5, 10), [8, 9])

    def test_end_equal_to_max_is_cut_at_max(self) -> None:
        self.assertEqual(ConstrainedRange(6, 4, 10), [6, 7, 8, 9])

    def test_count_larger_than_span_returns_whole_span(self) -> None:
        self.assertEqual(ConstrainedRange(2, 50, 10), list(range(10)))
        self.assertEqual(ConstrainedRange(2, 50, 10, minVal=4), [4, 5, 6, 7, 8, 9])

    def test_count_one_larger_than_span_returns_whole_span(self) -> None:
        self.assertEqual(ConstrainedRange(2, 11, 10), list(range(10)))

    def test_count_equal_to_span(self) -> None:
        self.assertEqual(ConstrainedRange(0, 10, 10), list(range(10)))

    def test_zero_count_inside_range_is_empty(self) -> None:
        self.assertEqual(ConstrainedRange(3, 0, 10), [])

    def test_result_stays_within_bounds(self) -> None:
        for start in range(-5, 15):
            for count in range(14):
                r = ConstrainedRange(start, count, 10)
                self.assertTrue(all(0 <= v < 10 for v in r), (start, count, r))
                self.assertLessEqual(len(r), count)


class TestApproxEqual(unittest.TestCase):
    """ApproxEqual is |a - b| < epsilon, strict, with a default epsilon of 0.01."""

    def test_default_epsilon(self) -> None:
        self.assertTrue(ApproxEqual(1.0, 1.005))
        self.assertFalse(ApproxEqual(1.0, 1.02))

    def test_comparison_is_strict(self) -> None:
        self.assertFalse(ApproxEqual(0.0, 0.5, epsilon=0.5))
        self.assertTrue(ApproxEqual(0.0, 0.25, epsilon=0.5))

    def test_custom_epsilon(self) -> None:
        self.assertTrue(ApproxEqual(10, 14, epsilon=5))
        self.assertFalse(ApproxEqual(10, 14, epsilon=3))

    def test_symmetric(self) -> None:
        self.assertEqual(ApproxEqual(1.0, 1.004), ApproxEqual(1.004, 1.0))

    def test_identical_values_equal(self) -> None:
        self.assertTrue(ApproxEqual(7.5, 7.5))

    def test_nan_is_never_equal(self) -> None:
        self.assertFalse(ApproxEqual(float("nan"), 1.0))


if __name__ == "__main__":
    unittest.main()
