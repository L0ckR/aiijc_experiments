import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scripts.evaluate_image_candidate import calibration_splits, load_predictions
from src.config import TARGET_COLUMNS


class ImageCandidateTests(unittest.TestCase):
    def test_full_oof_splits_keep_original_folds_disjoint(self):
        folds = np.array([0, 2, 1, 0, 1, 2])
        splits = calibration_splits(np.zeros((6, 11)), folds)
        seen = []
        for fold, (fit, valid) in enumerate(splits):
            self.assertFalse(set(fit) & set(valid))
            self.assertTrue((folds[valid] == fold).all())
            self.assertTrue((folds[fit] != fold).all())
            seen.extend(valid)
        self.assertEqual(sorted(seen), list(range(6)))

    def test_full_oof_rejects_incomplete_folds(self):
        with self.assertRaisesRegex(ValueError, 'requires folds'):
            calibration_splits(np.zeros((4, 11)), np.array([0, 0, 1, 1]))

    def test_aligns_probabilities_and_rejects_invalid_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'p.csv'
            frame = pd.DataFrame(np.full((2, len(TARGET_COLUMNS)), .3),
                                 columns=[f'p_{c}' for c in TARGET_COLUMNS])
            frame.insert(0, 'item_id', ['b', 'a'])
            frame.iloc[1, 1:] = .7
            frame.to_csv(path, index=False)
            result = load_predictions(path, ['a', 'b'])
            np.testing.assert_allclose(result[:, 0], [.7, .3])
            frame.iloc[0, 1] = np.nan
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'Invalid probabilities'):
                load_predictions(path, ['a', 'b'])

    def test_rejects_missing_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'p.csv'
            pd.DataFrame({'item_id': ['a', 'a']}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'Duplicate or missing'):
                load_predictions(path, ['a'])
            pd.DataFrame({'item_id': ['a']}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'Duplicate or missing'):
                load_predictions(path, ['b'])
