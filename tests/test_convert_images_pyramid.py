"""Characterization tests for the contrast settings the ConvertImagesInDict* family shares.

ConvertImagesInDictGpu, ConvertImagesInDictPyramid and ConvertImagesInDictGpuPyramid each check MinMax,
detect InputBpp from the first existing tile, default OutputBpp to InputBpp and Gamma to 1.0, and the GPU
paths normalise MinMax into 0..1. These tests pin those rules through the public functions, plus the PNG
``optimize`` flag every save adds and the mixed-shape CPU fallback of the GPU paths.
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import nornir_imageregistration
from nornir_imageregistration.core import _core

MINMAX = (1000.0, 50000.0)
GAMMA = 1.4


def _load(path: str) -> np.ndarray:
    """Load an output tile on the host."""
    return nornir_imageregistration.EnsureNumpyArray(nornir_imageregistration.LoadImage(path, backend='numpy'))


class _TileDir(unittest.TestCase):
    """Writes asymmetric 16-bit tiles into a temporary folder."""

    SHAPE = (64, 48)

    def setUp(self) -> None:
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name
        self._previous_lib = nornir_imageregistration.GetActiveComputationLib()
        self.addCleanup(nornir_imageregistration.SetActiveComputationLib, self._previous_lib)
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)

    def write_tiles(self, count: int = 3, shape: tuple[int, int] | None = None, prefix: str = 'src') -> list[str]:
        """Write *count* uint16 gradient-plus-noise tiles and return their paths."""
        h, w = shape or self.SHAPE
        rng = np.random.default_rng(7 + count + h)
        paths = []
        for i in range(count):
            rows = np.linspace(0, 40000, h)[:, None]
            cols = np.linspace(0, 25000, w)[None, :]
            img = np.clip(rows + cols + rng.integers(0, 2000, size=(h, w)), 0, 65535).astype(np.uint16)
            path = os.path.join(self.root, f'{prefix}_{i:02d}.png')
            nornir_imageregistration.SaveImage(path, img, bpp=16)
            paths.append(path)
        return paths

    def outputs(self, inputs: list[str], name: str, ext: str = '.png') -> dict[str, str]:
        """Map each input to an output path in folder *name*."""
        folder = os.path.join(self.root, name)
        os.makedirs(folder, exist_ok=True)
        return {p: os.path.join(folder, os.path.splitext(os.path.basename(p))[0] + ext) for p in inputs}

    def reference_pyramid(self, src: str, out_bpp: int, minmax, gamma, flip: bool = False,
                          flop: bool = False) -> list[np.ndarray]:
        """Level 1 and level 2 as the per-tile CPU helpers produce them, read back from disk."""
        level1 = _core._ConvertSingleImage(_core._LoadImageByExtension(src, None), Flip=flip, Flop=flop,
                                           MinMax=minmax, Gamma=gamma, Bpp=16)
        result = []
        for i, image in enumerate((level1, _core._downsample2x_cpu(level1))):
            path = os.path.join(self.root, f'ref_{os.path.basename(src)}_{i}.png')
            nornir_imageregistration.SaveImage(path, image, bpp=out_bpp)
            result.append(_load(path))
        return result


class TestConvertImagesInDictPyramidCpu(_TileDir):
    """CPU convert-plus-pyramid pins the shared contrast rules."""

    def test_levels_match_the_single_image_reference(self) -> None:
        """Level 1 is _ConvertSingleImage, level 2 its 2x downsample, both saved at OutputBpp."""
        srcs = self.write_tiles()
        level1 = self.outputs(srcs, 'L1')
        level2 = self.outputs(srcs, 'L2')
        self.assertTrue(_core.ConvertImagesInDictPyramid(level1, [level2], InputBpp=16, OutputBpp=8,
                                                         MinMax=MINMAX, Gamma=GAMMA))
        for src in srcs:
            ref1, ref2 = self.reference_pyramid(src, 8, MINMAX, GAMMA)
            np.testing.assert_array_equal(_load(level1[src]), ref1)
            np.testing.assert_array_equal(_load(level2[src]), ref2)
            self.assertEqual(_load(level1[src]).dtype, np.uint8)

    def test_defaults_detect_input_bpp_and_copy_it_to_output(self) -> None:
        """InputBpp=None, OutputBpp=None and Gamma=None mean 16, 16 and 1.0 for 16-bit tiles."""
        srcs = self.write_tiles()
        explicit, defaulted = self.outputs(srcs, 'explicit'), self.outputs(srcs, 'defaulted')
        _core.ConvertImagesInDictPyramid(explicit, [], InputBpp=16, OutputBpp=16, MinMax=MINMAX, Gamma=1.0)
        _core.ConvertImagesInDictPyramid(defaulted, [], MinMax=MINMAX)
        for src in srcs:
            np.testing.assert_array_equal(_load(defaulted[src]), _load(explicit[src]))
            self.assertEqual(_load(defaulted[src]).dtype, np.uint16)

    def test_input_bpp_comes_from_the_first_existing_tile(self) -> None:
        """A missing first input is skipped when detecting InputBpp."""
        srcs = self.write_tiles(count=2)
        missing = os.path.join(self.root, 'missing.png')
        mapping = {missing: os.path.join(self.root, 'missing_out.png')}
        mapping.update(self.outputs(srcs, 'out'))
        with mock.patch.object(_core.nornir_shared.images, 'GetImageBpp',
                               wraps=_core.nornir_shared.images.GetImageBpp) as get_bpp, \
                contextlib.suppress(FileNotFoundError):
            # Debug builds re-raise the missing tile's load error after the others convert.
            _core.ConvertImagesInDictPyramid(mapping, [], MinMax=MINMAX)
        get_bpp.assert_called_once_with(srcs[0])

    def test_every_save_defaults_output_bpp_to_input_bpp(self) -> None:
        """OutputBpp=None reaches SaveImage as InputBpp, not as None, on every level."""
        srcs = self.write_tiles(count=2)
        with mock.patch.object(_core, 'SaveImage', wraps=_core.SaveImage) as save:
            _core.ConvertImagesInDictPyramid(self.outputs(srcs, 'L1'), [self.outputs(srcs, 'L2')], InputBpp=16,
                                             MinMax=MINMAX)
        self.assertEqual(4, save.call_count)
        self.assertTrue(all(call.kwargs['bpp'] == 16 for call in save.call_args_list))

    def test_invalid_minmax_names_the_function(self) -> None:
        """A MinMax with min above max raises before any tile is read."""
        srcs = self.write_tiles(count=1)
        with self.assertRaisesRegex(ValueError, 'ConvertImagesInDictPyramid'):
            _core.ConvertImagesInDictPyramid(self.outputs(srcs, 'out'), [], MinMax=(5.0, 4.0))

    def test_equal_minmax_is_accepted(self) -> None:
        """min == max is not rejected by the MinMax check."""
        srcs = self.write_tiles(count=1)
        self.assertTrue(_core.ConvertImagesInDictPyramid(self.outputs(srcs, 'out'), [], InputBpp=16,
                                                         MinMax=(3000.0, 3000.0)))

    def test_empty_mapping_returns_false(self) -> None:
        """Nothing to convert returns False."""
        self.assertFalse(_core.ConvertImagesInDictPyramid({}, []))

    def test_png_saves_are_optimized_and_tif_saves_are_not(self) -> None:
        """Every level save passes optimize=True for .png only, with bpp=OutputBpp."""
        srcs = self.write_tiles(count=1)
        png, tif = self.outputs(srcs, 'png'), self.outputs(srcs, 'tif', '.tif')
        level2 = self.outputs(srcs, 'png2')
        with mock.patch.object(_core, 'SaveImage', wraps=_core.SaveImage) as save:
            _core.ConvertImagesInDictPyramid(png, [level2], InputBpp=16, OutputBpp=8, MinMax=MINMAX)
            _core.ConvertImagesInDictPyramid(tif, [], InputBpp=16, OutputBpp=8, MinMax=MINMAX)
        kwargs = {call.args[0]: call.kwargs for call in save.call_args_list}
        self.assertEqual(kwargs[png[srcs[0]]], {'bpp': 8, 'optimize': True})
        self.assertEqual(kwargs[level2[srcs[0]]], {'bpp': 8, 'optimize': True})
        self.assertEqual(kwargs[tif[srcs[0]]], {'bpp': 8})


@unittest.skipUnless(nornir_imageregistration.HasCudaDevice(), "needs a CUDA device")
class TestConvertImagesInDictGpuContrast(_TileDir):
    """GPU convert paths apply the same contrast rules as the CPU reference."""

    def setUp(self) -> None:
        super().setUp()
        nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)

    def _assert_close(self, actual: np.ndarray, expected: np.ndarray) -> None:
        np.testing.assert_allclose(actual.astype(np.float32), expected.astype(np.float32), atol=1.0)

    def test_gpu_pyramid_matches_cpu_and_mixed_shape_tile_uses_cpu(self) -> None:
        """Same-shape tiles match the CPU reference within 1; a different-shaped tile matches it exactly."""
        srcs = self.write_tiles() + self.write_tiles(count=1, shape=(32, 40), prefix='odd')
        level1 = self.outputs(srcs, 'L1')
        level2 = self.outputs(srcs, 'L2')
        self.assertTrue(_core.ConvertImagesInDictGpuPyramid(level1, [level2], InputBpp=16, OutputBpp=8,
                                                            MinMax=MINMAX, Gamma=GAMMA))
        for src in srcs[:-1]:
            ref1, ref2 = self.reference_pyramid(src, 8, MINMAX, GAMMA)
            self._assert_close(_load(level1[src]), ref1)
            self._assert_close(_load(level2[src]), ref2)
        ref1, ref2 = self.reference_pyramid(srcs[-1], 8, MINMAX, GAMMA)
        np.testing.assert_array_equal(_load(level1[srcs[-1]]), ref1)
        np.testing.assert_array_equal(_load(level2[srcs[-1]]), ref2)

    def test_gpu_pyramid_defaults(self) -> None:
        """MinMax=None is the full 16-bit range; OutputBpp and Gamma default to InputBpp and 1.0."""
        srcs = self.write_tiles()
        explicit, defaulted = self.outputs(srcs, 'explicit'), self.outputs(srcs, 'defaulted')
        _core.ConvertImagesInDictGpuPyramid(explicit, [], InputBpp=16, OutputBpp=16, MinMax=(0.0, 65535.0),
                                            Gamma=1.0)
        _core.ConvertImagesInDictGpuPyramid(defaulted, [])
        for src in srcs:
            np.testing.assert_array_equal(_load(defaulted[src]), _load(explicit[src]))
            self.assertEqual(_load(defaulted[src]).dtype, np.uint16)

    def test_gpu_convert_matches_cpu_and_mixed_shape_tile_uses_cpu(self) -> None:
        """ConvertImagesInDictGpu (flipped and flopped) matches the CPU reference; its mixed-shape fallback exactly."""
        srcs = self.write_tiles() + self.write_tiles(count=1, shape=(32, 40), prefix='odd')
        out = self.outputs(srcs, 'out')
        self.assertTrue(_core.ConvertImagesInDictGpu(out, Flip=True, Flop=True, InputBpp=16, OutputBpp=8,
                                                     MinMax=MINMAX, Gamma=GAMMA, batch_bytes=1))
        for src in srcs[:-1]:
            self._assert_close(_load(out[src]),
                               self.reference_pyramid(src, 8, MINMAX, GAMMA, flip=True, flop=True)[0])
        np.testing.assert_array_equal(_load(out[srcs[-1]]),
                                      self.reference_pyramid(srcs[-1], 8, MINMAX, GAMMA, flip=True, flop=True)[0])

    def test_gpu_convert_flip_without_flop_keeps_the_axes_apart(self) -> None:
        """Flip=True, Flop=False flips only axis 0, in the batch and the mixed-shape fallback alike."""
        srcs = self.write_tiles() + self.write_tiles(count=1, shape=(32, 40), prefix='odd')
        out = self.outputs(srcs, 'out')
        self.assertTrue(_core.ConvertImagesInDictGpu(out, Flip=True, Flop=False, InputBpp=16, OutputBpp=8,
                                                     MinMax=MINMAX, Gamma=GAMMA, batch_bytes=1))
        for src in srcs[:-1]:
            self._assert_close(_load(out[src]), self.reference_pyramid(src, 8, MINMAX, GAMMA, flip=True)[0])
        np.testing.assert_array_equal(_load(out[srcs[-1]]),
                                      self.reference_pyramid(srcs[-1], 8, MINMAX, GAMMA, flip=True)[0])

    def test_gpu_convert_defaults(self) -> None:
        """ConvertImagesInDictGpu: MinMax=None, OutputBpp=None, Gamma=None are full range, InputBpp, 1.0."""
        srcs = self.write_tiles()
        explicit, defaulted = self.outputs(srcs, 'explicit'), self.outputs(srcs, 'defaulted')
        _core.ConvertImagesInDictGpu(explicit, InputBpp=16, OutputBpp=16, MinMax=(0.0, 65535.0), Gamma=1.0)
        _core.ConvertImagesInDictGpu(defaulted)
        for src in srcs:
            np.testing.assert_array_equal(_load(defaulted[src]), _load(explicit[src]))
            self.assertEqual(_load(defaulted[src]).dtype, np.uint16)

    def test_invalid_minmax_names_the_function(self) -> None:
        """Both GPU entry points reject min above max with their own name."""
        srcs = self.write_tiles(count=1)
        with self.assertRaisesRegex(ValueError, 'ConvertImagesInDictGpuPyramid'):
            _core.ConvertImagesInDictGpuPyramid(self.outputs(srcs, 'a'), [], MinMax=(5.0, 4.0))
        with self.assertRaisesRegex(ValueError, 'ConvertImagesInDictGpu$'):
            _core.ConvertImagesInDictGpu(self.outputs(srcs, 'b'), MinMax=(5.0, 4.0))

    def test_png_saves_are_optimized(self) -> None:
        """GPU saves pass optimize=True for .png only, with bpp=OutputBpp."""
        srcs = self.write_tiles(count=2)
        png, tif = self.outputs(srcs, 'png'), self.outputs(srcs, 'tif', '.tif')
        level2 = self.outputs(srcs, 'png2')
        with mock.patch.object(_core, 'SaveImage', wraps=_core.SaveImage) as save:
            _core.ConvertImagesInDictGpuPyramid(png, [level2], InputBpp=16, OutputBpp=8, MinMax=MINMAX)
            _core.ConvertImagesInDictGpu(tif, InputBpp=16, OutputBpp=8, MinMax=MINMAX)
        kwargs = {call.args[0]: call.kwargs for call in save.call_args_list}
        for src in srcs:
            self.assertEqual(kwargs[png[src]], {'bpp': 8, 'optimize': True})
            self.assertEqual(kwargs[level2[src]], {'bpp': 8, 'optimize': True})
            self.assertEqual(kwargs[tif[src]], {'bpp': 8})


if __name__ == '__main__':
    unittest.main()
