import importlib.util, unittest
from pathlib import Path
import numpy as np, torch
P=Path(__file__).with_name('audit.py');S=importlib.util.spec_from_file_location('audit',P);A=importlib.util.module_from_spec(S);S.loader.exec_module(A)
class TestAuditHelpers(unittest.TestCase):
 def test_manual_metric(self):
  y=np.zeros((4,11),np.int8);y[:,0]=[0,1,1,0];y[:,10]=[0,1,1,0];b=y.copy();score,*_=A.manual(y,b);self.assertEqual(score,{'quality_f1':1.0,'artefacts_f1':1.0,'score':20.0})
 def test_stratified_bootstrap_zero(self):
  y=np.zeros((6,11),np.int8);y[:,0]=1;fold=np.repeat(np.arange(3),2).astype(np.int8);r=A.bootstrap(y,y.copy(),y.copy(),fold,20,7);self.assertEqual(r['mean'],0);self.assertEqual(r['ci95'],[0,0])
 def test_zero_model_replay_helper(self):
  torch.manual_seed(4);m=A.ShadedSiglipKDResidualHead(3,256);v=np.zeros((2,6,2304),np.float32);g=np.zeros((2,3),np.float32);s=np.zeros((2,6,2048),np.float32);p=A.predict(m.state_dict(),v,g,s,False);self.assertEqual(p.shape,(2,11));self.assertTrue(np.isfinite(p).all())
if __name__=='__main__':unittest.main()
