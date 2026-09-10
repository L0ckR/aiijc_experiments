import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from scripts.benchmark_component_scalar_incremental_r02 import (
    AVAILABILITY_COLUMN, COMPONENT_COLUMNS, component_block, defect_only_splice,
)


class TestComponentScalarIncrementalR02(unittest.TestCase):
    def test_component_ids_must_match_exactly(self):
        frame = pd.DataFrame({c: [1.0, 2.0, 3.0] for c in COMPONENT_COLUMNS}, index=['a', 'b', 'extra'])
        with self.assertRaises(ValueError):
            component_block(frame, ['a', 'b'], ['a'])

    def test_train_only_imputation_and_availability(self):
        frame = pd.DataFrame({c: [1.0, np.nan, 999.0] for c in COMPONENT_COLUMNS}, index=['a', 'b', 'c'])
        block, prep = component_block(frame, ['a', 'b', 'c'], ['a', 'b'])
        self.assertEqual(prep['medians_train1553'][COMPONENT_COLUMNS[0]], 1.0)
        self.assertEqual(block.loc['b', AVAILABILITY_COLUMN], 0.0)

    def test_defect_splice_preserves_quality(self):
        control = np.zeros((3, 11), dtype=np.uint8)
        control[:, -1] = [0, 1, 1]
        candidate = np.ones((3, 11), dtype=np.uint8)
        result = defect_only_splice(control, candidate)
        self.assertTrue(np.array_equal(result[:, :10], candidate[:, :10]))
        self.assertTrue(np.array_equal(result[:, -1], control[:, -1]))


if __name__ == '__main__':
    unittest.main()
