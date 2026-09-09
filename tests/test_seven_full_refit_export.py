import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from scripts.package_seven_full_refit import checked_array, check_replay
from scripts.audit_seven_full_refit_submission import manual_meta, manual_binary
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2


class FullRefitExportTests(unittest.TestCase):
    def test_id_order_and_probability_range_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.npz"
            np.savez(path, item_id=np.array(["b", "a"]), probability=np.zeros((2, 11)))
            with self.assertRaises(ValueError):
                checked_array(path, ["a", "b"])
            np.savez(path, item_id=np.array(["a", "b"]), probability=np.full((2, 11), np.nan))
            with self.assertRaises(ValueError):
                checked_array(path, ["a", "b"])

    def test_replay_must_cover_every_test_row(self):
        replay = dict(source="dino_current", fit_report_sha256="report", status="completed", passed=True,
                      labels_read=False, fit_performed=False, item_id=["a"], raw_max_abs=0,
                      predictions_sha256="prediction")
        with self.assertRaises(ValueError):
            check_replay(replay, "dino_current", ["a", "b"], "prediction", "report")
        replay["item_id"] = ["a", "b"]
        check_replay(replay, "dino_current", ["a", "b"], "prediction", "report")

    def test_coefficient_and_threshold_replay(self):
        rng = np.random.default_rng(21)
        x = rng.uniform(.02, .98, (40, 11, 7)); y = rng.integers(0, 2, (40, 11))
        models = [LogisticRegression(C=.1).fit(np.log(x[:, j] / (1-x[:, j])), y[:, j]) for j in range(11)]
        expected = np.column_stack([m.predict_proba(np.log(x[:, j] / (1-x[:, j])))[:, 1] for j, m in enumerate(models)])
        actual = manual_meta(models, x)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        recipe = fit_block_calibration_v2(y, expected, expected[:, :10])
        np.testing.assert_array_equal(manual_binary(actual, recipe), apply_block_calibration_v2(expected, expected[:, :10], recipe))


if __name__ == "__main__":
    unittest.main()
