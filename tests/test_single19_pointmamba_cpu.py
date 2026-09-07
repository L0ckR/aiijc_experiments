import numpy as np
import unittest
from src.single19_pointmamba_cpu import fps,adapter,RADIUS

class TestPointMambaCPU(unittest.TestCase):
 def test_fps_ties_and_invalid(self):
  assert fps(np.zeros((5,3)),5).tolist()==[0,1,2,3,4]
  with self.assertRaises(ValueError):fps(np.zeros((2,3)),3)
  with self.assertRaises(ValueError):fps(np.full((5,3),np.nan),3)
 
 def test_origin_removal_is_translation_sensitive(self):
  rng=np.random.default_rng(7);x=rng.uniform(-1,1,(2200,3));x[:10]=0
  a,s=adapter(x,'metric',True);b,t=adapter(x+4,'metric',True)
  assert s['removed']>=10 and t['removed']==0
  assert a['points'].shape==(2048,3) and a['neighbors'].shape==(128,32)
 
 def test_repeat_rng_independence_and_order_permutations(self):
  x=np.random.default_rng(2).normal(size=(2300,3));a,s=adapter(x)
  np.random.seed(55);np.random.random(99);b,t=adapter(x)
  assert s==t and all(np.array_equal(a[k],b[k]) for k in a)
  for order in a['orders']:assert sorted(order.tolist())==list(range(128))
  assert len(np.unique(a['sample_indices']))==2048
 
 def test_removal_can_make_contract_fail(self):
  with self.assertRaises(ValueError):adapter(np.zeros((3000,3)),'metric')

if __name__=='__main__':unittest.main()
