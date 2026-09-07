import unittest
import numpy as np
from scripts.screen_feature_ideas import standardize_visual_features


class VisualStandardizationTest(unittest.TestCase):
    def test_train_only_fit_and_constant_channel(self):
        x=np.random.default_rng(42).normal(size=(10,6,8)).astype(np.float32)
        x[:,:,0]=3
        changed=x.copy();changed[8:]+=100
        a,m,s=standardize_visual_features(x,np.arange(8))
        b,m2,s2=standardize_visual_features(changed,np.arange(8))
        np.testing.assert_array_equal(m,m2)
        np.testing.assert_array_equal(s,s2)
        np.testing.assert_array_equal(a[:8],b[:8])
        np.testing.assert_allclose(a[:8].mean(axis=(0,1)),0,atol=1e-6)
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue((np.abs(b)<=10).all())
        np.testing.assert_array_equal(x[:,:,0],3)
