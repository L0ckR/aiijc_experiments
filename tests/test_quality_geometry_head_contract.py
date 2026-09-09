import importlib.util
from pathlib import Path
import unittest

import numpy as np


RUNNER = (
    Path(__file__).resolve().parents[1]
    / "experiments/baseline_and_other/reports/20260909_post_refit_data_analysis_r01"
    / "cpu/run_quality_geometry_heads_r03.py"
)
SPEC = importlib.util.spec_from_file_location("quality_geometry_head_r03", RUNNER)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TestQualityGeometryHead(unittest.TestCase):
    def test_calibration_and_held_labels_do_not_change_fitted_predictions(self):
        x = np.array([
            [.1, 1.], [.2, 2.], [.8, 3.], [.9, 4.],
            [.4, 5.], [.6, np.nan], [.7, 7.], [.3, 8.],
        ], dtype="f4")
        labels = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype="i1")
        train = np.arange(4)
        cal = np.array([4, 5])
        held = np.array([6, 7])
        changed_labels = labels.copy()
        changed_labels[4:] = 1 - changed_labels[4:]
        first = MODULE.fit_predict("logistic_raw87", x, labels, train, cal, held, 42)
        second = MODULE.fit_predict("logistic_raw87", x, changed_labels, train, cal, held, 42)
        for expected, actual in zip(first, second):
            np.testing.assert_array_equal(expected, actual)
            self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(np.isfinite(MODULE.logit(np.array([0., 1.]))).all())

    def test_quality_column_preserves_threshold_optimizer_target_axis(self):
        labels = np.zeros((6, 11), dtype="i1")
        labels[:, 10] = [0, 1, 0, 1, 0, 1]
        indices = np.array([0, 1, 4, 5])
        quality = labels[indices, 10][:, None]
        probabilities = np.array([.1, .8, .3, .9])[:, None]
        self.assertEqual(quality.shape, probabilities.shape)
        thresholds = MODULE.optimize_f1_thresholds(quality, probabilities)
        self.assertEqual(thresholds.shape, (1,))
        np.testing.assert_array_equal(probabilities >= thresholds, quality)


if __name__ == "__main__":
    unittest.main()
