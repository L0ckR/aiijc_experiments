import importlib.util,unittest
from pathlib import Path
import numpy as np,torch
P=Path(__file__).with_name('audit.py');S=importlib.util.spec_from_file_location('router_audit',P);A=importlib.util.module_from_spec(S);S.loader.exec_module(A)
class Helpers(unittest.TestCase):
 def test_arm_masks_after_scaling(self):
  x=np.arange(3*A.D,dtype=np.float32).reshape(3,A.D)
  self.assertTrue(np.array_equal(A.context(x,'global'),np.zeros_like(x)));self.assertTrue(np.array_equal(A.context(x,'score_only')[:,:77],x[:,:77]));self.assertTrue(np.array_equal(A.context(x,'score_only')[:,77:],np.zeros_like(x[:,77:])))
 def test_independent_route_preserves_hard_source_and_soft_hull(self):
  state={'linear.weight':torch.zeros(7,A.D),'linear.bias':torch.tensor([0.,1.,2.,3.,4.,5.,6.])};x=np.ones((2,A.D),np.float32);e=np.array([[.1,.2,.3,.4,.5,.6,.7],[.7,.6,.5,.4,.3,.2,.1]],np.float64);w,i,h,s=A.route(state,x,e);self.assertTrue(np.array_equal(i,[6,6]));self.assertTrue(np.array_equal(h,e[:,6]));self.assertTrue((s>=e.min(1)).all() and (s<=e.max(1)).all());self.assertTrue(np.allclose(w.sum(1),1,rtol=0,atol=1e-6))
 def test_manual_full_score_support_weights_defects(self):
  y=np.zeros((3,11),np.int8);y[0,0]=1;y[:2,1]=1;y[:,10]=1;b=y.copy();b[2,1]=1;b[2,10]=0;s=A.fullscore(y,b);self.assertAlmostEqual(s['artefacts_f1'],(1+2*.8)/3);self.assertAlmostEqual(s['score'],10*(s['quality_f1']+s['artefacts_f1']))
if __name__=='__main__':unittest.main()
