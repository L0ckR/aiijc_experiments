import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from scripts.train_v2 import (
    TARGET_COLUMNS,
    ensure_output_contract,
    existing_fold_oof,
    fold_seed,
    immutable_training_config,
    save_fold_artifact,
    validate_args,
)


def args(**overrides):
    values = dict(data="data", backbone="convnext_tiny", folds=3, epochs=8, batch_size=4,
                  image_size=320, accumulation=2, lr=3e-4, workers=0,
                  normal_flip_mode="foreground", tta_mode="foreground", seed=42, fold=-1)
    values.update(overrides)
    return SimpleNamespace(**values)


class TrainV2ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.output = Path(self.temp.name) / "run"
        self.assignments = pd.DataFrame({"item_id": ["a", "b", "c"], "fold": [0, 1, 2]})

    def tearDown(self):
        self.temp.cleanup()

    def test_immutable_output_accepts_only_exact_continuation(self):
        config = immutable_training_config(args(), {"fixture": "one"})
        ensure_output_contract(self.output, config, self.assignments)
        ensure_output_contract(self.output, config, self.assignments)
        self.assertEqual(json.loads((self.output / "training_config.json").read_text()), config)
        with self.assertRaisesRegex(ValueError, "incompatible immutable training config"):
            ensure_output_contract(self.output, immutable_training_config(args(epochs=9), {"fixture": "one"}), self.assignments)
        changed = self.assignments.copy(); changed.loc[0, "fold"] = 2
        with self.assertRaisesRegex(ValueError, "incompatible immutable fold"):
            ensure_output_contract(self.output, config, changed)

    def test_existing_fold_oof_requires_complete_exact_artifact(self):
        expected = np.asarray(["a", "b"])
        self.output.mkdir()
        torch.save({"fold": 0, "base_seed": 42, "seed": 42, "epochs_completed": 8, "checkpoint_selection": "fixed_final_epoch"}, self.output / "fold_0.pt")
        columns = ["item_id", *[f"p_{target}" for target in TARGET_COLUMNS]]
        frame = pd.DataFrame([["a", *([.5] * len(TARGET_COLUMNS))], ["b", *([.5] * len(TARGET_COLUMNS))]], columns=columns)
        frame.to_csv(self.output / "oof_image_fold_0.csv", index=False)
        save_fold_artifact(self.output, 0, self.output / "fold_0.pt", self.output / "oof_image_fold_0.csv")
        restored = existing_fold_oof(self.output, 0, expected, 42, 8)
        self.assertEqual(restored.shape, (2, len(TARGET_COLUMNS)))
        self.assertTrue(np.isfinite(restored).all())
        (self.output / "fold_1.pt").write_bytes(b"partial")
        with self.assertRaisesRegex(FileExistsError, "partial"):
            existing_fold_oof(self.output, 1, np.asarray(["c"]), 42, 8)

    def test_existing_fold_rejects_out_of_range_probability_and_checkpoint_metadata(self):
        self.output.mkdir(); expected = np.asarray(["a"])
        columns = ["item_id", *[f"p_{target}" for target in TARGET_COLUMNS]]
        pd.DataFrame([["a", *([1.1] * len(TARGET_COLUMNS))]], columns=columns).to_csv(self.output / "oof_image_fold_0.csv", index=False)
        torch.save({"fold": 0, "base_seed": 42, "seed": 99, "epochs_completed": 8, "checkpoint_selection": "fixed_final_epoch"}, self.output / "fold_0.pt")
        save_fold_artifact(self.output, 0, self.output / "fold_0.pt", self.output / "oof_image_fold_0.csv")
        with self.assertRaisesRegex(ValueError, "seed/fold"):
            existing_fold_oof(self.output, 0, expected, 42, 8)
        torch.save({"fold": 0, "base_seed": 42, "seed": 42, "epochs_completed": 8, "checkpoint_selection": "fixed_final_epoch"}, self.output / "fold_0.pt")
        save_fold_artifact(self.output, 0, self.output / "fold_0.pt", self.output / "oof_image_fold_0.csv")
        with self.assertRaisesRegex(ValueError, "invalid"):
            existing_fold_oof(self.output, 0, expected, 42, 8)

    def test_fixed_final_epoch_metadata_contract_and_fold_seed(self):
        config = immutable_training_config(args(seed=101), {"fixture": "one"})
        self.assertEqual(config["checkpoint_selection"], "fixed_final_epoch")
        self.assertEqual(config["oof_inference"], "final_epoch_only")
        self.assertEqual(fold_seed(101, 2), 103)

    def test_invalid_epochs_reject_before_output_initialization(self):
        with self.assertRaisesRegex(ValueError, "epochs"):
            validate_args(args(epochs=0))
        self.assertFalse(self.output.exists())
        for overrides in ({'lr': float('nan')}, {'lr': float('inf')}, {'fold': -2}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_args(args(**overrides))


if __name__ == "__main__":
    unittest.main()
