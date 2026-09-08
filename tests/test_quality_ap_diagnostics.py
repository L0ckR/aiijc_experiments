import unittest
import numpy as np
from scripts.diagnose_nested_seven_quality_ap import reconcile


class QualityAPDiagnostics(unittest.TestCase):
    def test_product_and_max_with_nonzero_alpha(self):
        p=np.array([[.2,.4,.1,.1,.1,.1,.1,.1,.1,.1,.8]],dtype=float)
        product=reconcile(p,{'quality':{'alpha':.25,'rule':'product'}})
        maximum=reconcile(p,{'quality':{'alpha':.25,'rule':'max'}})
        self.assertAlmostEqual(product[0],.25*.8+.75*np.prod(1-p[0,:10]))
        self.assertAlmostEqual(maximum[0],.25*.8+.75*(1-p[0,:10].max()))
        self.assertNotEqual(product[0],maximum[0])

    def test_fold_specific_recipes_are_not_reused(self):
        p=np.tile(np.array([.1]*10+[.8]),(2,1))
        first=reconcile(p[:1],{'quality':{'alpha':1.,'rule':'product'}})[0]
        second=reconcile(p[1:],{'quality':{'alpha':0.,'rule':'max'}})[0]
        self.assertAlmostEqual(first,.8)
        self.assertAlmostEqual(second,.9)


if __name__=='__main__':unittest.main()
