import unittest
import numpy as np
from scripts.train_quality_weighted_expert_r01 import quality_weights, visual_and_neighbors
class TestQualityWeightedExpert(unittest.TestCase):
 def test_weights_preserve_required_budgets(self):
  q=np.array([1,1,0,0],np.int8); n=np.array([[1,2,2,2,2,2,2,2,2,2],[0,2,2,2,2,2,2,2,2,2],[0,1,3,3,3,3,3,3,3,3],[0,1,2,2,2,2,2,2,2,2]])
  w=quality_weights(q,n); self.assertTrue(np.allclose(w['uniform'],1)); self.assertTrue(np.isclose(w['good_x2'].mean(),1)); self.assertTrue(np.isclose(w['rare_good'][q==1].mean(),1)); self.assertTrue(np.allclose(w['rare_good'][q==0],1))
 def test_neighbors_exclude_self(self):
  rng=np.random.default_rng(7); d=rng.normal(size=(12,6,3)).astype('f4'); s=rng.normal(size=(12,6,5)).astype('f4'); d/=np.linalg.norm(d,axis=-1,keepdims=True);s/=np.linalg.norm(s,axis=-1,keepdims=True)
  views,n=visual_and_neighbors(d,s,12); self.assertEqual(views.shape,(12,6,8)); self.assertFalse(np.any(n==np.arange(12)[:,None]))
if __name__=='__main__':unittest.main()
