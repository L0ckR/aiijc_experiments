import unittest
import numpy as np
from build import fit_transform,relative,P
class Checks(unittest.TestCase):
 def test_fit_only(self):
  raw=np.array([[1.,np.nan],[3.,np.inf],[100.,7.]])
  x,m,s,i=fit_transform(raw,np.array([0,1]));self.assertTrue(np.array_equal(m,[2.,0.]));self.assertTrue(np.array_equal(s,[1.,1.]));self.assertTrue(np.array_equal(x[:2,1],[0.,0.]))
  raw[2]=[-100.,999.];_,m2,s2,_=fit_transform(raw,np.array([0,1]));np.testing.assert_array_equal(m,m2);np.testing.assert_array_equal(s,s2)
 def test_midrank_and_delta(self):
  x=np.array([[2.],[1.],[2.],[3.]]);nn=np.tile([1,2,3],(4,1));f=relative(x,nn,np.array([2.]));np.testing.assert_allclose(f[0],[0.,.5,.5])
 def test_saved_contract(self):
  z=np.load(P/'features.npz',allow_pickle=False);self.assertEqual(z['features'].shape,(8964,108));self.assertTrue(np.isfinite(z['features']).all());self.assertFalse(np.any(z['ids'][:,None]==z['reference_ids'][z['neighbor_indices']]));self.assertFalse(set(z['ids'][z['fold']==1])&set(z['reference_ids']));self.assertTrue(((z['features'][:,72:]>=0)&(z['features'][:,72:]<=1)).all())
if __name__=='__main__':unittest.main()
