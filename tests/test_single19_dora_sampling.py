import unittest,numpy as np
from src.single19_dora_sampling import sample_raw
class SamplingTests(unittest.TestCase):
 def test_open_boundary_not_repaired_deterministic(self):
  v=np.array([[0.,0,0],[1,0,0],[0,1,0]]);f=np.array([[0,1,2]]);before=v.copy()
  a,b,s=sample_raw(v,f,'a',64);np.random.seed(9);np.random.rand(100);x,y,t=sample_raw(v,f,'a',64)
  self.assertTrue(np.array_equal(a,x));self.assertTrue(np.array_equal(b,y));self.assertTrue(np.array_equal(before,v));self.assertEqual(s['boundary_edges'],3);self.assertTrue(s['sharp_fallback_uniform'])
 def test_crease_and_flipped_normals_stay_finite(self):
  v=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]]);f=np.array([[0,1,2],[1,0,3]])
  _,sharp,s=sample_raw(v,f,'crease',64);self.assertEqual(s['sharp_manifold_edges'],1);self.assertFalse(s['sharp_fallback_uniform']);self.assertTrue(np.isfinite(sharp).all())
 def test_degenerate_reject(self):
  with self.assertRaises(ValueError):sample_raw(np.zeros((3,3)),np.array([[0,1,2]]),'bad',64)
if __name__=='__main__':unittest.main()
