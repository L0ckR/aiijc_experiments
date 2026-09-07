import unittest

import numpy as np

from src.block_calibration import apply_block_calibration, fit_block_calibration
from src.metrics import enforce_quality_consistency, optimize_quality_blend, optimize_thresholds


class BlockCalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(246)
        self.labels = rng.integers(0, 2, (64, 11))
        self.quality = rng.uniform(.01, .99, (64, 11))
        self.defects = rng.uniform(.01, .99, (64, 10))

    def test_defect_source_cannot_change_quality_fit_or_predictions(self):
        other = 1-self.defects
        a = fit_block_calibration(self.labels, self.quality, self.defects)
        b = fit_block_calibration(self.labels, self.quality, other)
        for name in ('quality_alpha', 'quality_rule', 'quality_threshold'):
            self.assertEqual(a[name], b[name])
        np.testing.assert_array_equal(
            apply_block_calibration(self.quality, self.defects, a)[:, -1],
            apply_block_calibration(self.quality, other, b)[:, -1],
        )

    def test_quality_source_cannot_change_defects(self):
        a = fit_block_calibration(self.labels, self.quality, self.defects)
        b = fit_block_calibration(self.labels, 1-self.quality, self.defects)
        np.testing.assert_array_equal(a['defect_thresholds'], b['defect_thresholds'])
        np.testing.assert_array_equal(
            apply_block_calibration(self.quality, self.defects, a)[:, :10],
            apply_block_calibration(1-self.quality, self.defects, b)[:, :10],
        )

    def test_matches_separate_historical_calibrations(self):
        alpha, rule, thresholds, _ = optimize_quality_blend(self.labels, self.quality)
        expected = np.column_stack([
            self.defects >= optimize_thresholds(self.labels[:, :10], self.defects),
            enforce_quality_consistency(self.quality, alpha, rule)[:, -1] >= thresholds[-1],
        ])
        calibration = fit_block_calibration(self.labels, self.quality, self.defects)
        np.testing.assert_array_equal(apply_block_calibration(self.quality, self.defects, calibration), expected)

    def test_rejects_ambiguous_defect_tensor(self):
        with self.assertRaises(ValueError):
            fit_block_calibration(self.labels, self.quality, self.quality)


if __name__ == '__main__':
    unittest.main()
