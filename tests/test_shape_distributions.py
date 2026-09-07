import unittest
import numpy as np
from src.shape_distributions import shape_distributions


class TestShapeDistributions(unittest.TestCase):
    def test_rigid_scale_invariance_and_histograms(self):
        p=np.random.default_rng(42).normal(size=(2048,3))
        x=shape_distributions(p)
        rotation=np.linalg.qr(np.random.default_rng(43).normal(size=(3,3)))[0]
        np.testing.assert_allclose(x,shape_distributions(p@rotation*3+[1,2,3]),atol=1e-6)
        self.assertEqual(x.shape,(120,));self.assertTrue(np.isfinite(x).all())
        for offset in [0,40,80]:self.assertAlmostEqual(float(x[offset:offset+32].sum()),1)
