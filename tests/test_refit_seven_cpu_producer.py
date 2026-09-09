import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.refit_seven_cpu_producer import (  # noqa: E402
    CPU_SOURCES,
    ids_sha256,
    model_for,
    prepare_fit_predict,
    validate_full_job,
)


class FullRefitCpuContractTests(unittest.TestCase):
    def job(self, *, fit=None, predict=None):
        fit = ["train-1", "train-2"] if fit is None else fit
        predict = ["test-1"] if predict is None else predict
        return {
            "id": "stat-full", "source": "stat_current", "role": "full",
            "fit_ids": fit, "predict_ids": predict,
            "fit_ids_sha256": ids_sha256(fit), "predict_ids_sha256": ids_sha256(predict),
            "seed": 42, "output_dir": "out", "checkpoint_dir": "models",
        }

    def test_job_accepts_hashed_disjoint_full_ids(self):
        fit, predict = validate_full_job({}, self.job())
        self.assertEqual(fit, ["train-1", "train-2"])
        self.assertEqual(predict, ["test-1"])

    def test_job_rejects_checksum_and_train_test_overlap(self):
        bad_hash = self.job(); bad_hash["fit_ids_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_full_job({}, bad_hash)
        overlap = self.job(predict=["train-1"])
        overlap["predict_ids_sha256"] = ids_sha256(overlap["predict_ids"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_full_job({}, overlap)

    def test_fit_only_cleaner_does_not_use_test_values(self):
        train = pd.DataFrame(
            {"varying": [1.0, 2.0], "fit_constant": [7.0, 7.0], "duplicate": [1.0, 2.0]},
            index=["train-1", "train-2"],
        )
        test = pd.DataFrame(
            {"varying": [99.0], "fit_constant": [-999.0], "duplicate": [99.0]},
            index=["test-1"],
        )
        x_fit, x_test, cleaner = prepare_fit_predict(train, test, ["train-1", "train-2"], ["test-1"])
        self.assertEqual(cleaner.columns, ["varying"])
        self.assertEqual(cleaner.dropped["fit_constant"], "constant_on_fit")
        self.assertEqual(cleaner.dropped["duplicate"], "duplicate_of:varying")
        self.assertEqual(x_fit.columns.tolist(), ["varying"])
        self.assertEqual(x_test.iloc[0, 0], 99.0)

    def test_feature_schema_and_id_coverage_are_fail_closed(self):
        train = pd.DataFrame({"x": [1.0, 2.0]}, index=["train-1", "train-2"])
        wrong_schema = pd.DataFrame({"other": [3.0]}, index=["test-1"])
        with self.assertRaisesRegex(ValueError, "schema"):
            prepare_fit_predict(train, wrong_schema, ["train-1", "train-2"], ["test-1"])
        missing_test = pd.DataFrame({"x": [3.0]}, index=["other"])
        with self.assertRaisesRegex(ValueError, "coverage"):
            prepare_fit_predict(train, missing_test, ["train-1", "train-2"], ["test-1"])

    def test_frozen_cpu_recipes_are_exact(self):
        recipes = {
            "stat_current": {"iterations": 800, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 5.0,
                             "random_strength": 0.5, "bootstrap_type": "Bernoulli", "subsample": 0.85},
            "convnext_geometry": {"iterations": 1200, "depth": 7, "learning_rate": 0.045, "l2_leaf_reg": 5.0,
                                  "random_strength": 0.5, "bootstrap_type": "Bernoulli", "subsample": 0.85},
        }
        self.assertEqual(set(recipes), set(CPU_SOURCES))
        for name, recipe in recipes.items():
            params = model_for(recipe, seed=42, threads=4).get_params()
            self.assertEqual(params["iterations"], recipe["iterations"])
            self.assertEqual(params["depth"], recipe["depth"])
            self.assertEqual(params["bootstrap_type"], "Bernoulli")
            self.assertEqual(params["thread_count"], 4)


if __name__ == "__main__":
    unittest.main()
