import unittest
import numpy as np
from scripts.deep_data_audit import label_structure, quality_groups
from src.config import TARGET_COLUMNS


class DataAuditTest(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros((4, 11), dtype=np.int64)
        self.y[:, :10] = np.array([0, 1, 0, 1])[:, None]
        self.y[:, 1] = [0, 0, 1, 1]
        self.y[:, -1] = self.y[:, :10].sum(1) == 0

    def test_independent_labels_have_unit_lift(self):
        _, result = label_structure(self.y)
        pair = next(x for x in result['pairs'] if x['a'] == TARGET_COLUMNS[0] and x['b'] == TARGET_COLUMNS[1])
        self.assertEqual(pair['count'], 1)
        self.assertEqual(pair['lift'], 1)
        self.assertEqual(pair['p_b_given_a'], .5)

    def test_quality_groups_and_probabilities_rejected(self):
        cardinality, _ = label_structure(self.y)
        pred = self.y.copy()
        pred[1, -1] = 1
        result = quality_groups(self.y, pred, cardinality)
        self.assertEqual(result['all']['fp'], 1)
        for key, group in result['cardinality'].items():
            if int(key) > 0:
                self.assertIsNone(group['recall'])
                self.assertEqual(group['positives'], 0)
        with self.assertRaises(AssertionError):
            quality_groups(self.y, pred.astype(float) * .7, cardinality)

