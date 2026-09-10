import importlib.util, json, subprocess, sys, tempfile, unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("frozen5890_audit", HERE / "audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AuditUnitTests(unittest.TestCase):
    def test_actual_int8_binary_contract_and_invalid_values(self):
        probability = np.full((2, 11), .5, dtype=np.float32)
        binary = np.zeros((2, 11), dtype=np.int8)
        audit.validate_prediction_arrays(probability, binary, 2)
        with self.assertRaises(AssertionError):
            audit.validate_prediction_arrays(probability, binary.astype(bool), 2)
        binary[0, 0] = 2
        with self.assertRaises(AssertionError):
            audit.validate_prediction_arrays(probability, binary, 2)
        binary[0, 0] = 0
        probability[0, 0] = 1.1
        with self.assertRaises(AssertionError):
            audit.validate_prediction_arrays(probability, binary, 2)

    def test_cli_rejects_nonterminal_producer_before_final_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            producer_config = root / "producer.json"
            producer_config.write_text(json.dumps({"output": str(root / "missing-output")}) + "\n")
            audit_config = root / "audit.json"
            audit_config.write_text(json.dumps({"run_config": str(producer_config), "run_config_sha256": None}) + "\n")
            completed = subprocess.run([sys.executable, str(HERE / "audit.py"), "--config", str(audit_config)],
                                       text=True, capture_output=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("model producer is not terminal", completed.stderr)

    def test_manual_official_score_and_counts(self):
        y = np.zeros((4, 11), dtype=np.int8)
        y[[0, 1], 0] = 1
        y[[0, 2], 10] = 1
        binary = np.zeros_like(y)
        binary[[0, 2], 0] = 1
        binary[[0, 1], 10] = 1
        score, label_f1, tp, fp, fn = audit.manual_metrics(y, binary)
        self.assertAlmostEqual(label_f1[0], 0.5)
        self.assertAlmostEqual(label_f1[10], 0.5)
        self.assertEqual(score, {"quality_f1": 0.5, "artefacts_f1": 0.5, "score": 10.0})
        self.assertEqual((tp[0], fp[0], fn[0]), (1, 1, 1))
        self.assertEqual((tp[10], fp[10], fn[10]), (1, 1, 1))

    def test_paired_bootstrap_is_zero_for_identical_predictions(self):
        y = np.zeros((5, 11), dtype=np.int8)
        y[:, 0] = 1
        prediction = y.copy()
        result = audit.bootstrap(y, prediction, prediction, 25, 7)
        self.assertEqual(result["mean"], 0.0)
        self.assertEqual(result["ci95"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
