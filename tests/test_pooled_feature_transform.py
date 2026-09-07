import unittest
import numpy as np
from scripts.screen_pca_logistic import image_features


class PooledFeatureTransformTest(unittest.TestCase):
    def test_holdout_does_not_change_training_transform(self):
        x=np.random.default_rng(42).normal(size=(16,6,8)).astype(np.float32)
        shifted=x.copy();shifted[12:]+=100
        for components in (0,4):
            a,variance=image_features(x,12,components)
            b,_=image_features(shifted,12,components)
            np.testing.assert_allclose(a[:12],b[:12],atol=1e-5)
            self.assertEqual(a.shape,(16,components or 24))
            self.assertTrue(np.isfinite(a).all())
            if components==0:self.assertIsNone(variance)

    def test_invalid_inputs(self):
        x=np.ones((10,6,8),dtype=np.float32)
        for components in (-1,11):
            with self.assertRaises(ValueError):image_features(x,8,components)
        x[0,0,0]=np.nan
        with self.assertRaises(ValueError):image_features(x,8,0)
