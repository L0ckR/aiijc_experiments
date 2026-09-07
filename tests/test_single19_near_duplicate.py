import importlib.util,unittest,itertools
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
spec=importlib.util.spec_from_file_location('audit',Path(__file__).resolve().parents[1]/'scripts/single19_near_duplicate_audit.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
class NearTests(unittest.TestCase):
 def test_components_transitive_and_singletons(self):
  g=a.groups(5,[(0,1),(1,2)]);self.assertEqual(g[0],g[2]);self.assertNotEqual(g[0],g[3]);self.assertNotEqual(g[3],g[4])
 def test_group_ceiling_matches_bruteforce(self):
  g=a.groups(4,[(0,1)]);y=np.tile(np.array([[1],[0],[1],[0]]),(1,11));actual=a.grouped_f1_ceiling(y,g)['quality_f1'];u=np.unique(g);best=0
  for bits in itertools.product([0,1],repeat=len(u)):
   p=np.array([bits[np.flatnonzero(u==v)[0]] for v in g]);best=max(best,f1_score(y[:,-1],p,zero_division=0))
  self.assertAlmostEqual(actual,best)
if __name__=='__main__':unittest.main()
