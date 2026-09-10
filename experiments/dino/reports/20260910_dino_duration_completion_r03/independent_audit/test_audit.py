import importlib.util, json, tempfile, unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("duration_completion_audit", HERE / "audit.py")
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)


class DurationCompletionAuditTests(unittest.TestCase):
    def test_unpinned_primary_results_blocks_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "primary_results_sha256 is null"):
                audit.terminal_gate(Path(directory), {"primary_results_sha256": None})

    def test_schedules_expose_duration_and_schedule_confound(self):
        three, six = audit.schedule_learning_rates(3), audit.schedule_learning_rates(6)
        self.assertEqual(three[0], six[0]); self.assertNotEqual(three[:3], six[:3])

    def test_manual_metric_and_zero_bootstrap(self):
        y = np.zeros((5, 11), np.int8); y[:, 0] = 1
        score, *_ = audit.manual(y, y)
        self.assertEqual(score, {"quality_f1": 0.0, "artefacts_f1": 1.0, "score": 10.0})
        self.assertEqual(audit.bootstrap(y, y, y, 20, 4)["score_ci95"], [0.0, 0.0])

    def test_norm_tolerance_is_descriptive_but_update_is_gate(self):
        reference = {"block_gradient_norms": {key: 1.0 for key in ("8", "9", "10", "11")},
                     "sampled_parameter": "backbone.blocks.8.norm1.weight", "parameter_max_update": 1e-5}
        observed = json.loads(json.dumps(reference)); observed["block_gradient_norms"]["8"] = 2.0
        result = audit.first_update_audit(observed, reference, {"norm_rtol": 1e-5, "norm_atol": 1e-6})
        self.assertTrue(result["completion_gate_pass"])
        self.assertFalse(result["historical_all_norms_within_tolerance"])
        observed["parameter_max_update"] += 1e-12
        self.assertFalse(audit.first_update_audit(observed, reference, {"norm_rtol": 1e-5, "norm_atol": 1e-6})["completion_gate_pass"])

    def test_nonfinite_or_nonpositive_norm_fails_completion(self):
        reference = {"block_gradient_norms": {key: 1.0 for key in ("8", "9", "10", "11")},
                     "sampled_parameter": "p", "parameter_max_update": 1e-5}
        for value in (0.0, float("nan")):
            observed = json.loads(json.dumps(reference)); observed["block_gradient_norms"]["9"] = value
            self.assertFalse(audit.first_update_audit(observed, reference, {"norm_rtol": 1e-5, "norm_atol": 1e-6})["completion_gate_pass"])

    def test_binary_tensor_requires_int8_domain(self):
        valid = np.zeros((3, 11), dtype=np.int8)
        audit.require_binary_tensor(valid, (3, 11))
        with self.assertRaises(AssertionError):
            audit.require_binary_tensor(valid.astype(bool), (3, 11))
        invalid = valid.copy(); invalid[0, 0] = 2
        with self.assertRaises(AssertionError):
            audit.require_binary_tensor(invalid, (3, 11))


if __name__ == "__main__": unittest.main()
