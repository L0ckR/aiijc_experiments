import unittest
import numpy as np
from scripts.production_defect_f1_weights import f1_fit,simplex_grid
class F1GridTests(unittest.TestCase):
 def test_grid_counts(self):
  self.assertEqual(simplex_grid(3).shape,(66,3));self.assertEqual(simplex_grid(4).shape,(286,4))
 def test_nonidentifiable_exact_baseline(self):
  y=np.array([0.,1.]*5)
  for n in [3,4]:
   x=np.tile(np.linspace(.1,.9,len(y))[:,None],(1,n));w,_=f1_fit(x,y);np.testing.assert_array_equal(w,np.array([.45,.45,.1]+([0.] if n==4 else [])))
 def test_fit_subset_only_and_deterministic(self):
  y=np.array([0.,1.]*8);x=np.column_stack([.1+.8*y,.9-.8*y,np.full(len(y),.5)]);fit=np.arange(10);w,a=f1_fit(x[fit],y[fit]);x[10:]=999;y[10:]=1-y[10:];v,b=f1_fit(x[fit],y[fit]);np.testing.assert_array_equal(w,v);self.assertEqual(a,b)
 def test_explicit_A_boundary_included(self):
  y=np.array([0.,1.]*5);x=np.tile((.1+.8*y)[:,None],(1,4));w,r=f1_fit(x,y,extra=np.array([.23,.40,.37,0.]));self.assertEqual(r['candidate_count'],288)
