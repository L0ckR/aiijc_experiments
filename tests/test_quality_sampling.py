import unittest
import numpy as np
from scripts.screen_feature_ideas import quality_sampling_weights


class QualitySamplingTest(unittest.TestCase):
    def test_equal_class_mass_from_training_labels(self):
        y=np.zeros((10,11));y[:2,-1]=1
        weights=quality_sampling_weights(y)
        self.assertAlmostEqual(weights[:2].sum(),weights[2:].sum())
        self.assertTrue((weights>0).all())
        y[:,-1]=0
        with self.assertRaises(ValueError):quality_sampling_weights(y)
