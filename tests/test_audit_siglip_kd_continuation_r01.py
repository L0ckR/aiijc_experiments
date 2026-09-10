import importlib.util,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));P=ROOT/'scripts/audit_siglip_kd_continuation_r01.py';S=importlib.util.spec_from_file_location('audit',P);A=importlib.util.module_from_spec(S);S.loader.exec_module(A)
class AuditHelpers(unittest.TestCase):
 def test_manual_perfect(self):
  y=np.zeros((6,11),np.int8);y[:,0]=1;y[:,10]=1;s,*_=A.manual(y,y.copy());self.assertEqual(s['score'],20)
 def test_bootstrap_zero(self):
  y=np.zeros((6,11),np.int8);y[:,0]=1;b=y.copy();r=A.bootstrap(y,b,b,20,9);self.assertEqual(r['mean'],0);self.assertEqual(r['ci95'],[0,0])
 def test_preprocessing_list_array(self):
  a={'columns':['x'],'median':np.array([1],np.float32),'mean':np.array([2],np.float32),'std':np.array([3],np.float32),'dropped':[],'fit_ids_sha256':'h','kind':'k'};b={**a,'median':[1.]};A.same_preprocessing(a,b);b['median']=[2.]
  with self.assertRaises(AssertionError):A.same_preprocessing(a,b)
if __name__=='__main__':unittest.main()
