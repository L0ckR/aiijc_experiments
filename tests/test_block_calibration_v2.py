import json
import unittest

import numpy as np

from src.block_calibration_v2 import (
    apply_block_calibration_v2,
    fit_block_calibration_v2,
    recipe_from_json,
    recipe_to_json,
)
from src.config import TARGET_COLUMNS


class BlockCalibrationV2Tests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(19)
        labels = rng.integers(0, 2, size=(40, 11), dtype=np.int8)
        quality = rng.uniform(0.05, 0.95, size=(40, 11))
        defects = rng.uniform(0.05, 0.95, size=(40, 10))
        return labels, quality, defects

    def test_quality_and_defect_sources_are_isolated(self):
        labels, quality, defects = self.fixture()
        recipe = fit_block_calibration_v2(labels, quality, defects)
        baseline = apply_block_calibration_v2(quality, defects, recipe)
        changed_defects = apply_block_calibration_v2(quality, 1 - defects, recipe)
        changed_quality = apply_block_calibration_v2(1 - quality, defects, recipe)
        self.assertTrue(np.array_equal(baseline[:, -1], changed_defects[:, -1]))
        self.assertTrue(np.array_equal(baseline[:, :10], changed_quality[:, :10]))

    def test_json_roundtrip_and_version_rejection(self):
        labels, quality, defects = self.fixture()
        recipe = fit_block_calibration_v2(labels, quality, defects)
        restored = recipe_from_json(recipe_to_json(recipe))
        self.assertEqual(restored, recipe)
        self.assertEqual(restored["target_columns"], TARGET_COLUMNS)
        bad = json.loads(recipe_to_json(recipe)); bad["version"] = 1
        with self.assertRaises(ValueError):
            recipe_from_json(json.dumps(bad))
        for invalid_version in (2.0, True, "2"):
            bad = json.loads(recipe_to_json(recipe)); bad["version"] = invalid_version
            with self.assertRaises(ValueError):
                recipe_from_json(json.dumps(bad))
        for key, value in (("alpha", "0.5"), ("threshold", True)):
            bad = json.loads(recipe_to_json(recipe)); bad["quality"][key] = value
            with self.assertRaises(ValueError):
                recipe_from_json(json.dumps(bad))
        bad = json.loads(recipe_to_json(recipe)); bad["defects"]["thresholds"][0] = "0.5"
        with self.assertRaises(ValueError):
            recipe_from_json(json.dumps(bad))

    def test_probability_and_label_contracts(self):
        labels, quality, defects = self.fixture()
        with self.assertRaises(ValueError):
            fit_block_calibration_v2(labels, quality, defects[:, :-1])
        bad = quality.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_block_calibration_v2(labels, bad, defects)
        bad = defects.copy(); bad[0, 0] = 1.1
        with self.assertRaises(ValueError):
            fit_block_calibration_v2(labels, quality, bad)
        bad_labels = labels.copy(); bad_labels[0, 0] = 2
        with self.assertRaises(ValueError):
            fit_block_calibration_v2(bad_labels, quality, defects)

    def test_boundary_thresholds_and_all_negative(self):
        labels = np.zeros((2, 11), dtype=np.int8); labels[1, -1] = 1
        quality = np.zeros((2, 11)); quality[:, -1] = [0.9994, 0.9996]
        defects = np.ones((2, 10))
        recipe = fit_block_calibration_v2(labels, quality, defects)
        self.assertGreater(recipe["defects"]["thresholds"][0], 1.0)
        prediction = apply_block_calibration_v2(quality, defects, recipe)
        self.assertFalse(prediction[:, :10].any())
        self.assertTrue(np.array_equal(prediction[:, -1], labels[:, -1]))


if __name__ == "__main__":
    unittest.main()
