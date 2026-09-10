import importlib.util, json, subprocess, sys, tempfile, unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
module_spec = importlib.util.spec_from_file_location("frozen_supcon5890_audit", HERE / "audit.py")
audit = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(audit)


class FrozenSupConAuditTests(unittest.TestCase):
    def test_cli_terminal_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            producer = root / "producer.json"
            producer.write_text(json.dumps({"output": str(root / "missing")}) + "\n")
            config = root / "audit.json"
            config.write_text(json.dumps({"run_config": str(producer)}) + "\n")
            result = subprocess.run([sys.executable, str(HERE / "audit.py"), "--config", str(config)],
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("frozen5890 producer is not terminal", result.stderr)

    def test_manual_official_metric(self):
        y = np.zeros((4, 11), np.int8); binary = np.zeros_like(y)
        y[[0, 1], 0] = 1; binary[[0, 2], 0] = 1
        y[[0, 2], 10] = 1; binary[[0, 1], 10] = 1
        score, f1, tp, fp, fn = audit.manual_metrics(y, binary)
        self.assertEqual(score, {"quality_f1": .5, "artefacts_f1": .5, "score": 10.0})
        self.assertEqual(f1[[0, 10]].tolist(), [.5, .5])
        self.assertEqual((tp[0], fp[0], fn[0]), (1, 1, 1))

    def test_same_draw_bootstrap_separates_contributions(self):
        y = np.zeros((8, 11), np.int8); y[:, 0] = 1; y[:4, 10] = 1
        reference = y.copy(); candidate = y.copy()
        result = audit.bootstrap(y, reference, candidate, 25, 11)
        self.assertEqual(result["score_delta_mean"], 0.0)
        self.assertEqual(result["score_delta_ci95"], [0.0, 0.0])
        self.assertEqual(result["quality_contribution_ci95"], [0.0, 0.0])
        self.assertEqual(result["weighted_defect_contribution_ci95"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
