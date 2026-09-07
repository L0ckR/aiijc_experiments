import unittest

import numpy as np

from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.calibration_workflow_v2 import (
    apply_quality_blend_exact,
    optimize_quality_blend_exact,
    thresholds_to_legacy_json,
)
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency


class CalibrationWorkflowV2Tests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(611)
        labels = rng.integers(0, 2, size=(53, 11), dtype=np.int8)
        probabilities = rng.uniform(.02, .98, size=(53, 11)).astype(np.float64)
        return labels, probabilities

    def test_returns_old_11_threshold_shape_and_mapping(self):
        labels, probabilities = self.fixture()
        alpha, rule, thresholds, metrics = optimize_quality_blend_exact(labels, probabilities)
        self.assertIn(rule, ("product", "max"))
        self.assertIsInstance(alpha, float)
        self.assertEqual(thresholds.dtype, np.float64)
        self.assertEqual(thresholds.shape, (11,))
        self.assertEqual(list(thresholds_to_legacy_json(thresholds)), TARGET_COLUMNS)
        self.assertEqual(metrics, competition_score(labels, apply_quality_blend_exact(probabilities, alpha, rule, thresholds)))

    def test_float32_boundary_values_are_not_clipped(self):
        labels = np.zeros((3, 11), dtype=np.int8)
        labels[2, -1] = 1
        probabilities = np.ones((3, 11), dtype=np.float32)
        probabilities[:, -1] = np.array([0.0, np.nextafter(np.float32(1.0), np.float32(0.0)), 1.0], dtype=np.float32)
        _, _, thresholds, _ = optimize_quality_blend_exact(labels, probabilities)
        self.assertEqual(thresholds.dtype, np.float64)
        self.assertTrue(np.all(thresholds[:10] > 1.0))
        self.assertFalse(np.any(thresholds[:10] == .999))
        predicted = apply_quality_blend_exact(probabilities, 1.0, "product", thresholds)
        self.assertFalse(predicted[:, :10].any())

    def test_float64_prediction_agrees_with_pinned_v2_recipe(self):
        labels, probabilities = self.fixture()
        alpha, rule, thresholds, _ = optimize_quality_blend_exact(labels, probabilities)
        exact = apply_quality_blend_exact(probabilities, alpha, rule, thresholds)
        recipe = fit_block_calibration_v2(labels, probabilities, probabilities[:, :10])
        pinned = apply_block_calibration_v2(probabilities, probabilities[:, :10], recipe)
        self.assertTrue(np.array_equal(exact, pinned))
        # This independently checks that the old full-tensor application shape
        # produces the same decisions when evaluated in float64.
        adjusted = enforce_quality_consistency(probabilities.astype(np.float64), alpha, rule)
        manual = (adjusted >= thresholds).astype(np.int8)
        self.assertTrue(np.array_equal(exact, manual))

    def test_invalid_old_shape_is_rejected(self):
        _, probabilities = self.fixture()
        with self.assertRaises(ValueError):
            apply_quality_blend_exact(probabilities, .5, "product", np.ones(10))


if __name__ == "__main__":
    unittest.main()
