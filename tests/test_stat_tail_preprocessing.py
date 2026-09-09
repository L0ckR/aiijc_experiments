import unittest
import numpy as np
import pandas as pd
from scripts.stat_tail_moment_ablation_r03 import fit_preprocessing, transform


class TailPreprocessingTests(unittest.TestCase):
    def test_train_only_medians_and_name_rule(self):
        train = pd.DataFrame({'shape_mean': [1., 3., np.nan], 'shape_skew': [1., 9., 2.],
                              'shape_kurtosis': [2., 3., 4.], 'constant': [9., 9., 9.]}, index=['a', 'b', 'c'])
        recipe = fit_preprocessing(train, ['_skew', '_kurtosis'])
        self.assertEqual(recipe['columns'], ['shape_mean'])
        self.assertEqual(recipe['medians'], {'shape_mean': 2.})
        held = pd.DataFrame({'shape_mean': [np.nan, np.inf, 10000.]})
        np.testing.assert_array_equal(transform(held, recipe), [[2.], [2.], [10000.]])
        self.assertEqual(recipe['fit_ids'], ['a', 'b', 'c'])

    def test_serialized_preprocessing(self):
        import json
        frame = pd.DataFrame({'a': [1., np.nan, 4.], 'b': [2., 3., 4.]})
        recipe = fit_preprocessing(frame, [])
        np.testing.assert_array_equal(transform(frame, recipe), transform(frame, json.loads(json.dumps(recipe))))


if __name__ == '__main__':
    unittest.main()
