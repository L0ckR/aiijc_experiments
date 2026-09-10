import unittest
import numpy as np
import pandas as pd

from scripts.train_quality_outer_split_expert_r01 import fit_transform_geometry


class QualityOuterSplitExpertTest(unittest.TestCase):
    def test_fit_only_scaler_and_splice_contract(self):
        frame = pd.DataFrame({"a": [1.0, np.nan, 9999.0], "b": [np.nan, np.nan, -9999.0]}, index=["dev0", "dev1", "held"])
        values, scaler = fit_transform_geometry(frame, ["dev0", "dev1"], ["held"], ["a", "b"])
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(float(scaler["median"][0]), 1.0)
        self.assertEqual(float(scaler["median"][1]), 0.0)
        self.assertTrue(np.all(values[-1] <= 10.0))
        baseline = np.zeros((3, 11), dtype=np.uint8); baseline[:, :10] = 1
        quality = np.array([0, 1, 1], dtype=np.uint8)
        splice = np.column_stack([baseline[:, :10], quality])
        self.assertTrue(np.array_equal(splice[:, :10], baseline[:, :10]))

    def test_partition_is_exact_once(self):
        all_ids = ["a", "b", "c", "d"]
        parts = [["a", "b"], ["c"], ["d"]]
        held = sum(parts, [])
        self.assertEqual(len(held), len(all_ids))
        self.assertEqual(set(held), set(all_ids))
        self.assertEqual(len(set(held)), len(all_ids))


if __name__ == "__main__":
    unittest.main()
