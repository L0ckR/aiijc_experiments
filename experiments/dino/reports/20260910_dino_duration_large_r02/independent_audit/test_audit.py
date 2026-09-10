import importlib.util, json, subprocess, sys, tempfile, unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
module_spec = importlib.util.spec_from_file_location("duration_audit", HERE / "audit.py")
audit = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(audit)


class DurationAuditTests(unittest.TestCase):
    def test_terminal_gate_rejects_missing_run(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "not terminal"):
                audit.terminal_gate(Path(directory))

    def test_schedules_make_confound_explicit(self):
        three, six = audit.schedule_learning_rates(3), audit.schedule_learning_rates(6)
        self.assertEqual(three[0], six[0])
        self.assertNotEqual(three[:3], six[:3])
        self.assertEqual(len(six), 6)

    def test_manual_metric_and_zero_bootstrap(self):
        y = np.zeros((5, 11), np.int8); y[:, 0] = 1
        score, *_ = audit.manual(y, y)
        self.assertEqual(score, {"quality_f1": 0.0, "artefacts_f1": 1.0, "score": 10.0})
        result = audit.bootstrap(y, y, y, 20, 4)
        self.assertEqual(result["score_ci95"], [0.0, 0.0])

    def test_preprocessing_list_array_equivalence(self):
        left = {"columns": ["a"], "dropped": [], "kind": "saved", "fit_ids_sha256": "x",
                "median": [1.0], "mean": [2.0], "std": [3.0]}
        right = {**left, "median": np.asarray([1.0]), "mean": np.asarray([2.0]), "std": np.asarray([3.0])}
        audit.same_preprocessing(left, right)
        right["std"] = np.asarray([4.0])
        with self.assertRaises(AssertionError): audit.same_preprocessing(left, right)

    def test_real_geometry_transform_with_saved_scaler_shape(self):
        columns = [f"geometry_{index}" for index in range(766)]
        values = np.arange(766, dtype=np.float32)
        values[0] = np.nan
        frame = pd.DataFrame([values], index=["toy"], columns=columns)
        scaler = {"columns": columns, "median": [7.0] * 766,
                  "mean": np.zeros(766), "std": np.ones(766)}
        transformed = audit.transform_geometry(frame, ["toy"], scaler)
        self.assertEqual(transformed.shape, (1, 766))
        self.assertEqual(transformed.dtype, np.float32)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(float(transformed[0, 0]), 7.0)

    def test_first_update_guard_recomputed_at_boundary(self):
        reference = {"block_gradient_norms": {key: 1.0 for key in ("8", "9", "10", "11")},
                     "sampled_parameter": "backbone.blocks.8.norm1.weight",
                     "parameter_max_update": 1e-5}
        observed = json.loads(json.dumps(reference))
        observed["block_gradient_norms"]["8"] += 1.1e-5
        passed = audit.independent_first_update_comparison(
            observed, reference, {"norm_rtol": 1e-5, "norm_atol": 1e-6})
        self.assertTrue(passed["pass"])
        observed["block_gradient_norms"]["8"] += 1e-7
        failed = audit.independent_first_update_comparison(
            observed, reference, {"norm_rtol": 1e-5, "norm_atol": 1e-6})
        self.assertFalse(failed["pass"])
        observed = json.loads(json.dumps(reference)); observed["parameter_max_update"] += 1e-12
        self.assertFalse(audit.independent_first_update_comparison(
            observed, reference, {"norm_rtol": 1e-5, "norm_atol": 1e-6})["pass"])


if __name__ == "__main__": unittest.main()
