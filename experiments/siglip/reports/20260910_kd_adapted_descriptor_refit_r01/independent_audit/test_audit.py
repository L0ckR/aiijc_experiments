import importlib.util,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).with_name('audit.py');S=importlib.util.spec_from_file_location('audit',P);A=importlib.util.module_from_spec(S);S.loader.exec_module(A)
class Helpers(unittest.TestCase):
 def test_manual_positive_f1(self):
  y=np.zeros((4,11),np.int8);y[:,0]=[0,1,1,0];y[:,10]=[0,1,1,0];score,*_=A.manual(y,y.copy());self.assertEqual(score,{'quality_f1':1.,'artefacts_f1':1.,'score':20.})
 def test_mixed_stage_keys(self):
  runs=[{'checkpoint':'/absolute/model.pt'}];self.assertEqual(A.stage_keys('relative/output',runs),['/absolute/model.pt','relative/output/raw_all_four_before_calibration.npz','relative/output/binaries_before_held.npz','relative/output/recipes.json'])
 def test_paired_zero(self):
  y=np.zeros((9,11),np.int8);y[:,0]=1;r=A.bootstrap(y,y.copy(),y.copy(),20,3);self.assertEqual(r['mean'],0);self.assertEqual(r['ci95'],[0,0])
if __name__=='__main__':unittest.main()
