"""Readers divide crushed tiles by a flagged section's shade field (tile shading correction, phase 2).

Plan ``.cursor/plans/tile_shading_correction.plan.md`` section 3: every reader that applies the per-tile gain also
divides by the normalized shade field, evaluated at the tile's size and level. Here: the load step
(``LoadImage(crush_shading=...)``), ``Tile`` and ``mosaic_tileset.CreateFromMosaic(tile_shading=...)``. Without a
field (unflagged sections, legacy and LM filters) the load is unchanged.
"""
import os
import pickle
import tempfile
import typing
import unittest

import nornir_imageregistration
import numpy as np
from nornir_imageregistration import noise_crush, tile_gains, tile_shading
from nornir_imageregistration.files.mosaicfile import MosaicFile
from nornir_imageregistration.noise_crush import CrushParams

#: 16-bit codes of 4 counts: quantization stays far below the 0.002 flatness asked of the correction.
_PARAMS = CrushParams(k=2.5, step=4, sigma=1.6, offset=-100, bits=16, source_dtype='uint16')
#: A vertical ramp of about +-4% with some curvature (RC3-v2 artifact sections: about -3% to +3%).
_RAW = (1.0, 0.004, 0.04, 0.006, -0.002, -0.01)
_COEFFICIENTS = tuple(float(c) / float(tile_shading.evaluate(_RAW, 512, 512).mean()) for c in _RAW)
_TILE = 96
_BASE = 3000.0


def _counts_to_codes(counts: np.ndarray, params: CrushParams) -> np.ndarray:
    """Codes of counts: ``counts ~= (code + 0.5) * step + offset``."""
    return np.clip(np.rint((counts - params.offset) / params.step - 0.5), 0, params.max_code).astype(
        params.storage_dtype)


def _unit_to_counts(unit: np.ndarray, params: CrushParams) -> np.ndarray:
    return (np.asarray(unit, dtype=np.float64) * params.max_code + 0.5) * params.step + params.offset


def _host(image) -> np.ndarray:
    """A NumPy copy of an image the active backend may hold on the GPU."""
    return np.asarray(image.get() if hasattr(image, 'get') else image)


def _write_shaded_tile(path: str, gain: float | None, shape: tuple[int, int] = (_TILE, _TILE)) -> None:
    """A flat section at ``_BASE`` counts seen through the field and the tile's gain."""
    counts = _BASE * tile_shading.evaluate(_COEFFICIENTS, *shape) * (1.0 if gain is None else gain)
    noise_crush.save_crushed_png(path, _counts_to_codes(counts, _PARAMS), _PARAMS)
    if gain is not None:
        tile_gains.stamp_gain_png(path, gain)


class TestLoadDividesByTheField(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _load(self, path: str, shading, dtype: typing.Any = np.float64,
              value_scale: float | None = _PARAMS.max_code) -> np.ndarray:
        return np.asarray(nornir_imageregistration.LoadImage(path, dtype=dtype, value_scale=value_scale,
                                                                crush_shading=shading, backend='numpy'))

    def test_ramp_comes_out_flat(self) -> None:
        for gain in (None, 1.25, 0.8):
            path = os.path.join(self.dir, f'ramp_{gain}.png')
            _write_shaded_tile(path, gain)
            before = _unit_to_counts(self._load(path, None), _PARAMS)
            after = _unit_to_counts(self._load(path, _COEFFICIENTS), _PARAMS)
            # The tile is shaded before (about 8% top to bottom) and flat within 0.002 after, at the section's level.
            self.assertGreater(float(np.ptp(before) / before.mean()), 0.05)
            self.assertLess(float(np.abs(after / _BASE - 1.0).max()), 0.002, gain)

    def test_field_is_evaluated_at_the_tiles_own_size(self) -> None:
        """A coarser level's tile (fewer pixels over the same field of view) is corrected as well."""
        path = os.path.join(self.dir, 'level4.png')
        _write_shaded_tile(path, 1.1, shape=(24, 32))
        after = _unit_to_counts(self._load(path, _COEFFICIENTS), _PARAMS)
        self.assertEqual(after.shape, (24, 32))
        self.assertLess(float(np.abs(after / _BASE - 1.0).max()), 0.002)

    def test_assembly_dtype_is_corrected_too(self) -> None:
        """Assembly loads tiles as float16 (``default_image_dtype``); the correction holds within its precision."""
        path = os.path.join(self.dir, 'f16.png')
        _write_shaded_tile(path, 1.25)
        after = _unit_to_counts(self._load(path, _COEFFICIENTS, dtype=np.float16), _PARAMS)
        self.assertLess(float(np.abs(after / _BASE - 1.0).max()), 0.004)

    def test_no_field_is_bit_identical(self) -> None:
        path = os.path.join(self.dir, 'plain.png')
        _write_shaded_tile(path, 1.25)
        for dtype in (np.float16, np.float32):
            default = np.asarray(nornir_imageregistration.LoadImage(
                path, dtype=dtype, value_scale=_PARAMS.max_code, backend='numpy'))
            np.testing.assert_array_equal(self._load(path, None, dtype=dtype), default)

    def test_field_needs_the_crush_unit(self) -> None:
        """Without value_scale (legacy and LM filters) the field is not applied: the load is unchanged."""
        path = os.path.join(self.dir, 'legacy.png')
        _write_shaded_tile(path, None)
        np.testing.assert_array_equal(self._load(path, _COEFFICIENTS, value_scale=None),
                                      self._load(path, None, value_scale=None))

    def test_tile_without_crush_chunk_is_unchanged(self) -> None:
        image = np.full((4, 4), 0.5, dtype=np.float32)
        self.assertFalse(noise_crush.apply_unit_shading(image, None, _COEFFICIENTS))
        np.testing.assert_array_equal(image, np.full((4, 4), 0.5, dtype=np.float32))

    def test_field_that_is_not_positive_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            tile_shading.inverse_field((1.0, 0.0, 2.0, 0.0, 0.0, 0.0), 8, 8)


class TestAppliedCoefficients(unittest.TestCase):

    _RECORD: typing.ClassVar[dict[str, str]] = {'TileShading': tile_shading.format_coefficients(_COEFFICIENTS), 'TileShadingChecksum': 'abc'}

    def test_flagged_field_is_applied(self) -> None:
        attributes = dict(self._RECORD, TileShadingFlagged='True')
        applied = tile_shading.applied_coefficients(attributes)
        assert applied is not None
        np.testing.assert_allclose(np.asarray(applied), np.asarray(_COEFFICIENTS), atol=1e-6)
        self.assertEqual(tile_shading.applied_checksum(attributes), 'abc')

    def test_unflagged_field_is_applied_too(self) -> None:
        """James, 2026-12-14: every section is corrected; ``TileShadingFlagged`` is a recorded judgement only."""
        for attributes in (dict(self._RECORD, TileShadingFlagged='False'), dict(self._RECORD)):
            self.assertIsNotNone(tile_shading.applied_coefficients(attributes), attributes)
            self.assertEqual(tile_shading.applied_checksum(attributes), 'abc')

    def test_missing_field_is_not_applied(self) -> None:
        for attributes in ({}, {'TileShadingFlagged': 'True'}):
            self.assertIsNone(tile_shading.applied_coefficients(attributes), attributes)
            self.assertIsNone(tile_shading.applied_checksum(attributes), attributes)


class TestMosaicTilesetCarriesTheField(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.names = []
        mosaic = MosaicFile()
        for i, (x0, y0) in enumerate(((0, 0), (_TILE, 0))):
            name = f'{i:03d}.png'
            _write_shaded_tile(os.path.join(self.dir, name), (1.2, 0.9)[i])
            mosaic.ImageToTransformString[name] = (
                f'GridTransform_double_2_2 vp 8 {x0} {y0} {x0 + _TILE} {y0} {x0} {y0 + _TILE} {x0 + _TILE} '
                f'{y0 + _TILE} fp 7 0 1 1 0 0 {_TILE} {_TILE}')
            self.names.append(name)
        self.mosaic_path = os.path.join(self.dir, 't.mosaic')
        mosaic.Save(self.mosaic_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _transform(self) -> nornir_imageregistration.ITransform:
        mosaic = nornir_imageregistration.Mosaic.LoadFromMosaicFile(self.mosaic_path)
        return mosaic.ImageToTransform[self.names[0]]

    def _assemble(self, **kwargs) -> np.ndarray:
        tileset = nornir_imageregistration.mosaic_tileset.CreateFromMosaic(
            self.mosaic_path, self.dir, image_to_source_space_scale=1, tile_value_scale=_PARAMS.max_code, **kwargs)
        image, _mask = tileset.AssembleImage(FixedRegion=None, target_space_scale=1.0)
        return _host(image)

    def test_assembled_section_is_flat(self) -> None:
        counts = _unit_to_counts(self._assemble(tile_shading=_COEFFICIENTS), _PARAMS)[2:-2, 2:-2]
        self.assertLess(float(np.abs(counts / _BASE - 1.0).max()), 0.004)  # float16 assembly
        uncorrected = _unit_to_counts(self._assemble(), _PARAMS)[2:-2, 2:-2]
        self.assertGreater(float(np.ptp(uncorrected) / _BASE), 0.05)

    def test_no_field_is_bit_identical(self) -> None:
        np.testing.assert_array_equal(self._assemble(tile_shading=None), self._assemble())

    def test_tile_keeps_the_field_across_processes(self) -> None:
        tile = nornir_imageregistration.tile.Tile(self._transform(), os.path.join(self.dir, self.names[0]), 1, 0,
                                                  value_scale=_PARAMS.max_code, shading=_COEFFICIENTS)
        copy = pickle.loads(pickle.dumps(tile))
        np.testing.assert_array_equal(_host(copy.Image), _host(tile.Image))
        self.assertEqual(copy._shading, tile._shading)  # the pickled state is what is tested

    def test_tile_without_value_scale_ignores_the_field(self) -> None:
        tile = nornir_imageregistration.tile.Tile(self._transform(), os.path.join(self.dir, self.names[0]), 1, 0,
                                                  shading=_COEFFICIENTS)
        self.assertIsNone(tile._shading)


if __name__ == '__main__':
    unittest.main()
