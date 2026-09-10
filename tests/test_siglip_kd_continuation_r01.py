"""CPU-only contract tests for the unexecuted SigLIP KD continuation runner."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_siglip_kd_continuation_r01 import (
    same_preprocessing,
    validate_partition,
    verify_parent,
)
from src.nested_seven_contract import ids_sha256


def partition():
    dev = [f"d{i}" for i in range(3976)]
    cal = [f"c{i}" for i in range(1985)]
    held = [f"h{i}" for i in range(3003)]
    return dev, cal, held


def parent(seed=42, teacher="teacher-sha"):
    dev, cal, held = partition()
    return {
        "outer": 0,
        "seed": seed,
        "arm": "stack7_kd",
        "epochs": 40,
        "training_ids": dev,
        "training_ids_sha256": ids_sha256(dev),
        "calibration_ids": cal,
        "calibration_ids_sha256": ids_sha256(cal),
        "held_ids": held,
        "held_ids_sha256": ids_sha256(held),
        "teacher_inputs_sha256": teacher,
        "geometry_preprocessing": {"fit_ids_sha256": ids_sha256(dev)},
    }


class ContinuationContractTest(unittest.TestCase):
    def test_partition_rejects_overlap(self):
        dev, cal, held = partition()
        cal[0] = dev[0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            validate_partition({"dev_ids": dev, "cal_ids": cal, "held_ids": held})

    def test_parent_rejects_wrong_seed(self):
        dev, cal, held = partition()
        with self.assertRaisesRegex(ValueError, "wrong parent endpoint"):
            verify_parent(parent(seed=43), 42, dev, cal, held, "teacher-sha")

    def test_parent_rejects_partition_and_hash(self):
        dev, cal, held = partition()
        bad = parent(); bad["held_ids"] = held[::-1]
        with self.assertRaisesRegex(ValueError, "wrong parent partition"):
            verify_parent(bad, 42, dev, cal, held, "teacher-sha")
        bad = parent(); bad["training_ids_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "wrong parent partition"):
            verify_parent(bad, 42, dev, cal, held, "teacher-sha")

    def test_parent_rejects_teacher_and_geometry_fit(self):
        dev, cal, held = partition()
        with self.assertRaisesRegex(ValueError, "teacher or geometry"):
            verify_parent(parent(teacher="other"), 42, dev, cal, held, "teacher-sha")
        bad = parent(); bad["geometry_preprocessing"]["fit_ids_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "teacher or geometry"):
            verify_parent(bad, 42, dev, cal, held, "teacher-sha")

    def test_preprocessing_accepts_list_array_representation_only_when_values_match(self):
        left = {"columns": ["a", "b"], "dropped": [], "fit_ids_sha256": "x",
                "median": np.array([1, 2], np.float32), "mean": np.array([3, 4], np.float32),
                "std": np.array([5, 6], np.float32)}
        right = copy.deepcopy(left); right["median"] = [1.0, 2.0]
        self.assertTrue(same_preprocessing(left, right))
        right["std"] = [5.0, 7.0]
        self.assertFalse(same_preprocessing(left, right))


if __name__ == "__main__":
    unittest.main()
