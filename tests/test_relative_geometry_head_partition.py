import unittest
import numpy as np
import pandas as pd
from scripts.relative_geometry_head_probe import evaluation_partition


class PartitionTest(unittest.TestCase):
    def test_fold_selection_uses_ids_not_input_order(self):
        ids = pd.Series(['c', 'a', 'b'])
        folds = pd.DataFrame({'item_id': ['a', 'b', 'c'], 'fold': [0, 1, 2]}).set_index('item_id')
        values, fit, held = evaluation_partition(ids, folds, 1)
        np.testing.assert_array_equal(values, [2, 0, 1])
        self.assertEqual(ids.iloc[held].tolist(), ['b'])
        self.assertEqual(set(ids.iloc[fit]), {'a', 'c'})
        _, fit0, held0 = evaluation_partition(ids, folds, 0)
        self.assertEqual(ids.iloc[held0].tolist(), ['a'])
        self.assertEqual(set(ids.iloc[fit0]), {'b', 'c'})

    def test_unknown_fold_rejected(self):
        ids = pd.Series(['a', 'b'])
        folds = pd.DataFrame({'fold': [0, 1]}, index=['a', 'b'])
        with self.assertRaises(ValueError):
            evaluation_partition(ids, folds, 9)
