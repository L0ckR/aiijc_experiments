import unittest
import numpy as np
from scripts.screen_feature_ideas import compress_auxiliary


class AuxiliaryPCATest(unittest.TestCase):
    def test_fit_ignores_heldout(self):
        x=np.random.default_rng(42).normal(size=(20,10)).astype(np.float32)
        changed=x.copy();changed[12:]*=100
        a,meta=compress_auxiliary(x,np.arange(12),4)
        b,other=compress_auxiliary(changed,np.arange(12),4)
        self.assertEqual(a.shape,(20,4))
        np.testing.assert_allclose(a[:12],b[:12])
        for key in meta:np.testing.assert_allclose(meta[key],other[key])
