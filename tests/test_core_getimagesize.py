"""Pin core.GetImageSize dispatch for each accepted argument kind."""

import unittest

import numpy as np

import nornir_imageregistration
from nornir_imageregistration.core import GetImageSize


class TestGetImageSize(unittest.TestCase):
    def test_ndarray_returns_shape_as_int_array(self) -> None:
        result = GetImageSize(np.zeros((3, 5), dtype=np.uint8))
        self.assertEqual(result.tolist(), [3, 5])
        self.assertTrue(np.issubdtype(result.dtype, np.integer))

    def test_list_and_nested_list(self) -> None:
        a = np.zeros((3, 5))
        b = np.zeros((7, 2))
        self.assertEqual(GetImageSize([a, b]).tolist(), [[3, 5], [7, 2]])
        self.assertEqual(GetImageSize([[a], [b]]).tolist(), [[[3, 5]], [[7, 2]]])

    def test_str_uses_file_size(self) -> None:
        from unittest.mock import patch
        with patch("nornir_shared.images.GetImageSize", return_value=(4, 6)) as get_size:
            self.assertEqual(GetImageSize("x.png"), (4, 6))
        get_size.assert_called_once_with("x.png")

    def test_unexpected_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            GetImageSize(5)  # type: ignore[arg-type]

    def test_exported_from_package(self) -> None:
        self.assertIs(nornir_imageregistration.GetImageSize, GetImageSize)


if __name__ == "__main__":
    unittest.main()
