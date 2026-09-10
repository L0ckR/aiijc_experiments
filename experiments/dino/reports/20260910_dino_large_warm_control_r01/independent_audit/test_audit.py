import importlib.util, tempfile, unittest
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("warm_audit", HERE / "audit.py")
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)

class AuditTests(unittest.TestCase):
    def test_terminal_gate_rejects_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "not terminal"):
                audit.terminal_gate(Path(directory))

    def test_manual_counts_and_score(self):
        y = np.zeros((3, 11), np.int8); y[:, 0] = [1, 1, 0]; y[:, 10] = [1, 0, 1]
        b = y.copy(); b[1, 0] = 0
        score, f1, tp, fp, fn = audit.manual(y, b)
        self.assertEqual((tp[0], fp[0], fn[0]), (1, 0, 1))
        self.assertAlmostEqual(f1[0], 2 / 3)
        self.assertAlmostEqual(score["score"], 10 * (1 + 2 / 3))

    def test_zero_paired_bootstrap(self):
        y = np.zeros((8, 11), np.int8); y[:, 0] = 1
        result = audit.bootstrap(y, y, y, 30, 7)
        self.assertEqual(result["score_ci95"], [0.0, 0.0])

    def test_raw_cache_is_cast_without_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); values = np.full((2, 6, 1536), 2.0, np.float16)
            np.save(root / "cache.npy", values)
            (root / "ids.csv").write_text("item_id\na\nb\n")
            loaded = audit.raw_cache(root / "cache.npy", root / "ids.csv", ["b", "a"])
            self.assertEqual(loaded.dtype, np.float32)
            self.assertTrue(np.array_equal(loaded, values[[1, 0]].astype(np.float32)))
            self.assertEqual(float(loaded[0, 0, 0]), 2.0)

if __name__ == "__main__": unittest.main()
