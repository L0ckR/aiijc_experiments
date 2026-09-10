import importlib.util, json, subprocess, sys, tempfile, unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
module_spec = importlib.util.spec_from_file_location("supcon_audit", HERE / "audit.py")
audit = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(audit)


class SupConAuditTests(unittest.TestCase):
    def test_cli_terminal_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            producer = root / "producer.json"
            producer.write_text(json.dumps({"output": str(root / "missing")}) + "\n")
            spec = root / "audit.json"
            spec.write_text(json.dumps({"run_config": str(producer)}) + "\n")
            result = subprocess.run([sys.executable, str(HERE / "audit.py"), "--config", str(spec)],
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("four-fit producer is not terminal", result.stderr)

    def test_manual_weighted_score(self):
        y = np.zeros((4, 11), np.int8); binary = np.zeros_like(y)
        y[[0, 1], 0] = 1; binary[[0, 2], 0] = 1
        y[[0, 2], 10] = 1; binary[[0, 1], 10] = 1
        score, f1, tp, fp, fn = audit.manual_metrics(y, binary)
        self.assertEqual(score, {"quality_f1": .5, "artefacts_f1": .5, "score": 10.0})
        self.assertEqual(f1[[0, 10]].tolist(), [.5, .5])
        self.assertEqual((tp[0], fp[0], fn[0]), (1, 1, 1))

    def test_block_calibration_binary_dtype_is_int8(self):
        y = np.zeros((8, 11), np.int8)
        y[:4, 0] = 1; y[4:, 10] = 1
        probability = np.linspace(.01, .99, 88, dtype=np.float32).reshape(8, 11)
        recipe = audit.fit_block_calibration_v2(y, probability, probability[:, :10])
        binary = audit.apply_block_calibration_v2(probability, probability[:, :10], recipe)
        self.assertEqual(binary.dtype, np.int8)

    def test_identical_paired_bootstrap_is_zero(self):
        y = np.zeros((6, 11), np.int8); y[:, 0] = 1
        result = audit.bootstrap(y, y, y, 20, 3)
        self.assertEqual(result["mean"], 0.0)
        self.assertEqual(result["ci95"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
