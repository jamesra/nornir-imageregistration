"""The finalize stability epsilon follows the max travel (q002324, James 2026-12-30: derive the absolute gates)."""

from __future__ import annotations

import unittest

import numpy as np

import nornir_imageregistration
from nornir_imageregistration.refine_shared.finalize import (
    FINALIZE_STABILITY_EPSILON_TRAVEL_FRACTION,
    FinalizeSettings,
    finalize_stability_epsilon,
)
from nornir_imageregistration.settings.grid_refinement import GridRefinement


class TestFinalizeStabilityEpsilon(unittest.TestCase):
    def test_production_cell_reproduces_old_fixed_value(self) -> None:
        """Grid16 production cell 256 px: max travel sqrt(256) = 16 px, epsilon 0.5 px (the old fixed value)."""
        self.assertEqual(finalize_stability_epsilon(np.sqrt(256.0)), 0.5)

    def test_scales_with_travel(self) -> None:
        self.assertAlmostEqual(finalize_stability_epsilon(40.0), 40.0 * FINALIZE_STABILITY_EPSILON_TRAVEL_FRACTION)

    def test_settings_derive_when_unset_and_keep_explicit(self) -> None:
        self.assertEqual(FinalizeSettings(max_travel_for_finalization=16.0).finalize_stability_epsilon_px, 0.5)
        self.assertEqual(FinalizeSettings(max_travel_for_finalization=16.0,
                                          finalize_stability_epsilon_px=0.2).finalize_stability_epsilon_px, 0.2)

    def test_grid_refinement_default_follows_cell(self) -> None:
        image = np.full((512, 512), 0.5, dtype=nornir_imageregistration.default_image_dtype())
        stats = nornir_imageregistration.ImageStats.Create(image)
        settings = GridRefinement(target_image=image, source_image=image.copy(), target_image_stats=stats,
                                  source_image_stats=stats, cell_size=256, single_thread_processing=True)
        self.assertEqual(settings.finalize_stability_epsilon_px,
                         finalize_stability_epsilon(float(settings.max_travel_for_finalization)))
        self.assertEqual(FinalizeSettings.from_grid_refinement(settings).finalize_stability_epsilon_px,
                         settings.finalize_stability_epsilon_px)


if __name__ == '__main__':
    unittest.main()
