import unittest
import numpy as np
from src.primitive_features import primitive_residuals


class TestPrimitiveFeatures(unittest.TestCase):
    def test_sphere_and_invariance(self):
        p=np.random.default_rng(42).normal(size=(2048,3));p/=np.linalg.norm(p,axis=1,keepdims=True)
        x=primitive_residuals(p)
        self.assertEqual(x.shape,(60,))
        self.assertLess(x[14],1e-6)
        np.testing.assert_allclose(x,primitive_residuals(p*7+[2,4,8]),atol=1e-6)

    def test_plane(self):
        p=np.random.default_rng(42).normal(size=(2048,3));p[:,2]=0
        x=primitive_residuals(p)
        self.assertEqual(x[2],0)
        self.assertTrue(np.isfinite(x).all())
