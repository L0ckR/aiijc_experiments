import unittest
import numpy as np
from scripts.compare_single_models import evaluate


class SingleModelEvaluationTest(unittest.TestCase):
    def test_identical_probabilities_have_identical_metrics(self):
        rng=np.random.default_rng(7)
        y=rng.integers(0,2,(60,11));p=.1+.8*y
        idx=np.arange(60)
        splits=[(idx[idx%3!=k],idx[idx%3==k]) for k in range(3)]
        result,pred=evaluate(y,p,splits)
        self.assertEqual(result['cross_calibrated']['score'],20.)
        np.testing.assert_array_equal(pred,y)
