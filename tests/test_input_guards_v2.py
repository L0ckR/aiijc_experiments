from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
import subprocess

import numpy as np
import pandas as pd
from PIL import Image

from src.data import MultiViewDataset
from src.data_v2 import MultiViewDatasetStrict
from src.input_contracts import authoritative_test_ids, require_exact_id_coverage
from src.paths import build_file_index
from src.paths_v2 import build_file_index_strict
from src.config import SUBMISSION_COLUMNS


def png(path: Path):
    Image.new("RGB", (6, 1), (128, 128, 128)).save(path)


class InputGuardsV2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_strict_file_index_preserves_unique_legacy_mapping_and_rejects_duplicate(self):
        png(self.root / "one.png"); png(self.root / "two.png")
        self.assertEqual(build_file_index_strict(self.root, ".png"), build_file_index(self.root, ".png"))
        (self.root / "nested").mkdir(); png(self.root / "nested" / "one.png")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_file_index_strict(self.root, ".png")

    def test_strict_dataset_matches_legacy_for_complete_geometry_and_keeps_cell_imputation(self):
        png(self.root / "one.png")
        frame = pd.DataFrame({"item_id": ["one"]})
        geometry = pd.DataFrame({"item_id": ["one"], "a": [np.nan], "b": [3.0]})
        index = {"one": self.root / "one.png"}
        legacy = MultiViewDataset(frame, index, geometry, train=False)
        strict = MultiViewDatasetStrict(frame, index, geometry, train=False)
        self.assertEqual(strict.feature_names, legacy.feature_names)
        self.assertTrue(np.array_equal(strict.geometry, legacy.geometry))
        self.assertEqual(strict.geometry.tolist(), [[0.0, 3.0]])

    def test_strict_dataset_rejects_missing_geometry_duplicate_ids_and_columns(self):
        png(self.root / "one.png")
        frame = pd.DataFrame({"item_id": ["one"]}); index = {"one": self.root / "one.png"}
        with self.assertRaisesRegex(ValueError, "missing"):
            MultiViewDatasetStrict(frame, index, pd.DataFrame({"item_id": ["other"], "a": [1.0]}))
        with self.assertRaisesRegex(ValueError, "item_id"):
            MultiViewDatasetStrict(frame, index, pd.DataFrame({"item_id": ["one", "one"], "a": [1.0, 2.0]}))
        duplicate_columns = pd.DataFrame([["one", 1.0, 2.0]], columns=["item_id", "a", "a"])
        with self.assertRaisesRegex(ValueError, "unique columns"):
            MultiViewDatasetStrict(frame, index, duplicate_columns)
        with self.assertRaisesRegex(ValueError, "image index has duplicate"):
            MultiViewDatasetStrict(frame, {"one": self.root / "one.png", 1: self.root / "one.png", "1": self.root / "one.png"}, pd.DataFrame({"item_id": ["one"], "a": [1.0]}))

    def test_authoritative_ids_and_exact_coverage_reject_disagreement(self):
        data = self.root / "data"; root = data / "AIC_data"; data.mkdir(); root.mkdir()
        pd.DataFrame({"item_id": ["a", "b"]}).to_csv(data / "test.csv", index=False)
        pd.DataFrame({"item_id": ["a", "b"]}).to_csv(root / "test.csv", index=False)
        self.assertEqual(authoritative_test_ids(data, root), ["a", "b"])
        require_exact_id_coverage(["b", "a"], ["a", "b"], name="unordered valid mapping")
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            require_exact_id_coverage(["a"], ["a", "b"], name="short mapping")
        pd.DataFrame({"item_id": ["a", "c"]}).to_csv(root / "test.csv", index=False)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            authoritative_test_ids(data, root)

    def test_organizer_aic_data_parent_test_csv_and_root_conflict(self):
        data = self.root / "data"; root = data / "AIC_data"; data.mkdir(); root.mkdir()
        pd.DataFrame({"item_id": ["a", "b"]}).to_csv(data / "test.csv", index=False)
        self.assertEqual(authoritative_test_ids(root, root), ["a", "b"])
        pd.DataFrame({"item_id": ["a", "wrong"]}).to_csv(root / "test.csv", index=False)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            authoritative_test_ids(root, root)

    def test_custom_root_does_not_inherit_unrelated_parent_test_csv(self):
        parent = self.root / "parent"; root = parent / "custom_root"; parent.mkdir(); root.mkdir()
        pd.DataFrame({"item_id": ["wrong-project"]}).to_csv(parent / "test.csv", index=False)
        with self.assertRaises(FileNotFoundError):
            authoritative_test_ids(root, root)

    def test_validate_submission_requires_authoritative_ids_and_independent_png_coverage(self):
        from scripts.validate_submission import main
        data = self.root / "data"; root = data / "AIC_data"; images = root / "test"
        images.mkdir(parents=True)
        pd.DataFrame({"item_id": ["a"]}).to_csv(data / "test.csv", index=False)
        pd.DataFrame({"item_id": ["a"], "OUTPUT:quality": [1]}).to_csv(root / "train.csv", index=False)
        png(images / "a.png")
        submission = self.root / "submission.csv"
        pd.DataFrame([["a", *([0] * len(SUBMISSION_COLUMNS))]], columns=["item_id", *SUBMISSION_COLUMNS]).to_csv(submission, index=False)
        with patch.object(sys, "argv", ["validate_submission.py", str(submission), "--data", str(data)]):
            main()
        (images / "b.png").write_bytes(b"extra")
        with patch.object(sys, "argv", ["validate_submission.py", str(submission), "--data", str(data)]):
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                main()

    def test_validate_submission_binary_guard_survives_python_optimized_mode(self):
        data = self.root / "data"; root = data / "AIC_data"; images = root / "test"; images.mkdir(parents=True)
        pd.DataFrame({"item_id": ["a"]}).to_csv(data / "test.csv", index=False)
        pd.DataFrame({"item_id": ["a"], "OUTPUT:quality": [1]}).to_csv(root / "train.csv", index=False)
        png(images / "a.png")
        submission = self.root / "invalid.csv"
        pd.DataFrame([["a", *([2] * len(SUBMISSION_COLUMNS))]], columns=["item_id", *SUBMISSION_COLUMNS]).to_csv(submission, index=False)
        script = Path(__file__).resolve().parents[1] / "scripts" / "validate_submission.py"
        result = subprocess.run([sys.executable, "-O", str(script), str(submission), "--data", str(data)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Predictions must be binary", result.stderr)

    def test_predict_stat_features_rejects_missing_saved_feature_before_reindex(self):
        from scripts import predict_stat_features
        models = self.root / "models"; full = models / "full_train"; full.mkdir(parents=True)
        (full / "manifest.json").write_text('{"full_refit": true}')
        (full / "features.json").write_text('{"columns": ["required"]}')
        (models / "calibration.json").write_text('{"quality_alpha": 0.5, "quality_rule": "product", "thresholds": [0.5]}')
        frame = pd.DataFrame({"other": [1.0], "log_faces": [1.0]}, index=pd.Index(["a"], name="item_id"))
        with patch.object(sys, "argv", ["predict_stat_features.py", "--data", str(self.root), "--models", str(models), "--test-ids", str(self.root / "ids.csv")]), \
             patch.object(predict_stat_features, "assemble", return_value=(frame, None, None)), \
             patch.object(predict_stat_features, "resolve_data_root", return_value=self.root), \
             patch.object(predict_stat_features, "authoritative_test_ids", return_value=["a"]):
            with self.assertRaisesRegex(ValueError, "missing test feature columns"):
                predict_stat_features.main()


if __name__ == "__main__":
    unittest.main()
