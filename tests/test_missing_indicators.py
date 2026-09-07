import unittest
import numpy as np
import pandas as pd
from scripts.screen_feature_ideas import missingness_features


class MissingIndicatorsTest(unittest.TestCase):
    def test_train_only_selection(self):
        frame=pd.DataFrame({'a':[1,np.nan,2],'b':[1,2,np.nan],'c':[np.nan,np.nan,1]})
        values, names=missingness_features(frame,[0,1])
        self.assertEqual(names,['a'])
        np.testing.assert_array_equal(values[:,0],[0,1,0])
