import unittest,numpy as np
from src.single19_quality_curriculum import curriculum_weights
class Tests(unittest.TestCase):
 def test_selection_and_population_budget(self):
  p=np.array([.99,.8,.7,.6,.1,.01,.2,.3,.4,.9]);y=np.array([0]*5+[1]*5)
  w,r=curriculum_weights(p,y);self.assertEqual(r['false_positive']['selected_indices'],[0]);self.assertEqual(r['false_negative']['selected_indices'],[5]);self.assertAlmostEqual(float(w[:5].sum()),5,places=5);self.assertAlmostEqual(float(w[5:].sum()),5,places=5);self.assertAlmostEqual(w[0]/w[1],2)
 def test_disabled_and_no_errors(self):
  w,_=curriculum_weights([.9,.1],[0,1],False);np.testing.assert_array_equal(w,[1,1]);w,_=curriculum_weights([.1,.9],[0,1]);np.testing.assert_array_equal(w,[1,1])
 def test_invalid(self):
  with self.assertRaises(ValueError):curriculum_weights([float('nan')],[0])
if __name__=='__main__':unittest.main()
