import unittest
import numpy as np
from scripts.evaluate_stack7_saved_additions_r01 import binary, probability, bootstrap_all, stats

class SavedAdditionsTests(unittest.TestCase):
    def test_fractional_binary_is_rejected_before_cast(self):
        x=np.zeros((2,11));x[0,0]=.7
        with self.assertRaises(ValueError):binary(x,2)

    def test_float32_probability_preserves_values_in_float64(self):
        x=np.full((3,11),np.float32(.123456));result=probability(x,3)
        self.assertEqual(result.dtype,np.float64)
        self.assertTrue(np.array_equal(result.astype(np.float32),x))

    def test_defect_only_change_is_in_score_interval(self):
        y=np.zeros((20,11),dtype=np.int8);y[:10,-1]=1;y[10:,0]=1
        base=y.copy();base[:,0]=0;new=y.copy()
        comps=[{'name':'new','baseline':'base'}]
        bootstrap_all(y,{'base':base,'new':new},comps)
        self.assertEqual(stats(y,new)['score']-stats(y,base)['score'],10)
        self.assertEqual(comps[0]['conditional_ci95']['score'],[10.,10.])
        self.assertEqual(comps[0]['conditional_ci95']['quality_points'],[0.,0.])

if __name__=='__main__':unittest.main()
