import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.run_strong_oof_queue import merge_oof
from src.config import TARGET_COLUMNS


class OofAssemblyTest(unittest.TestCase):
    def test_alignment_and_wrong_fold_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / 'labels.csv'
            folds = root / 'folds.csv'
            pd.DataFrame({'item_id': ['a', 'b', 'c']}).to_csv(labels, index=False)
            pd.DataFrame({'item_id': ['a', 'b', 'c'], 'fold': [0, 1, 2]}).to_csv(folds, index=False)
            sources = []
            for fold, item in enumerate(['a', 'b', 'c']):
                path = root / f'{fold}.csv'
                row = {'item_id': item, **{'p_' + c: (fold + 1) / 10 for c in TARGET_COLUMNS}}
                pd.DataFrame([row]).to_csv(path, index=False)
                sources.append({'path': str(path), 'fold': fold})
            result = merge_oof(sources[::-1], root / 'merged.csv', labels, folds)
            self.assertEqual(result['rows'], 3)
            merged = pd.read_csv(root / 'merged.csv')
            self.assertEqual(merged.item_id.tolist(), ['a', 'b', 'c'])
            self.assertAlmostEqual(merged.iloc[0, 1], .1)
            with self.assertRaises(ValueError):
                merge_oof([sources[0], sources[0], sources[2]], root / 'wrong.csv', labels, folds)
            with self.assertRaises(ValueError):
                merge_oof([dict(sources[0], fold=1), sources[1], sources[2]], root / 'wrong2.csv', labels, folds)

