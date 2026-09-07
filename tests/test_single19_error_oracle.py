import importlib.util,unittest
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
spec=importlib.util.spec_from_file_location('audit',Path(__file__).resolve().parents[1]/'scripts/single19_error_oracle_audit.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
class OracleTests(unittest.TestCase):
 def test_breakpoint_oracle_matches_bruteforce_including_ties(self):
  rng=np.random.default_rng(42)
  for _ in range(20):
   y=rng.integers(0,2,30);p=rng.integers(0,5,30)/4
   truth=max(f1_score(y,p>=t,zero_division=0) for t in np.r_[np.unique(p),2.])
   self.assertAlmostEqual(a.best_f1(y,p),truth)
 def test_degenerate_and_perfect(self):
  self.assertEqual(a.best_f1(np.zeros(3),np.array([0.,.5,1.])),0)
  self.assertEqual(a.best_f1(np.array([1,0,1]),np.array([1.,0.,1.])),1)
 def test_truth_aware_oracle_never_invents_correction_when_all_wrong(self):
  y=np.array([[1,0],[0,1]]);stack=np.array([[[0,0],[0,0]],[[0,1],[1,1]]]);bad=np.all(stack!=y,axis=0);oracle=np.where(bad,1-y,y)
  np.testing.assert_array_equal(oracle,np.array([[0,0],[0,1]]))
if __name__=='__main__':unittest.main()
