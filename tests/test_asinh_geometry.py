import unittest
import numpy as np
from scripts.screen_feature_ideas import asinh_geometry


class TestAsinhGeometry(unittest.TestCase):
    def test_fits_train_only_and_handles_zero(self):
        values=np.array([[-2.,0],[1,0],[4,0],[1000,0]],dtype=np.float32)
        a,fit=asinh_geometry(values,[0,1,2])
        values[-1]=[-100000,100000]
        b,other=asinh_geometry(values,[0,1,2])
        np.testing.assert_equal(a[:3],b[:3])
        for key in fit:np.testing.assert_equal(fit[key],other[key])
        self.assertTrue(np.isfinite(b).all())
        self.assertTrue(np.all(np.diff(a[:3,0])>0))
