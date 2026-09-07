import unittest
import numpy as np
from scripts.production_defect_learned_weights import simplex_fit,bce_objective_gradient
class SimplexTests(unittest.TestCase):
 def test_convex_signal_and_constraints(self):
  y=np.array([0.,1.]*12);good=.1+.8*y;bad=1-good;x=np.column_stack([good,bad,np.full(len(y),.5)]);w,m=simplex_fit(x,y);self.assertTrue(m['success']);self.assertAlmostEqual(w.sum(),1);self.assertGreater(w[0],.999);self.assertGreaterEqual(w.min(),0)
 def test_fourth_signal_and_deterministic(self):
  y=np.array([0.,1.]*12);x=np.column_stack([np.full(len(y),.5)]*3+[.1+.8*y]);a,_=simplex_fit(x,y);b,_=simplex_fit(x,y);np.testing.assert_array_equal(a,b);self.assertGreater(a[3],.999)

 def test_gradient_finite_difference_interior(self):
  x=np.array([[.1,.8,.4],[.9,.3,.6],[.2,.4,.7]],np.float64);y=np.array([0.,1.,0.]);w=np.array([.3,.4,.3]);self.check_gradient(x,y,w,1e-6)
 def test_gradient_finite_difference_clipped(self):
  # Strictly outside clipping boundaries, plus an interior row; no kink differentiation.
  x=np.array([[1e-8,2e-8,3e-8],[1.,1.,1.],[.2,.4,.6]],np.float64);y=np.array([1.,0.,1.]);w=np.array([.4,.4,.4]);self.check_gradient(x,y,w,1e-6)
 def check_gradient(self,x,y,w,h):
  _,analytic=bce_objective_gradient(x,y,w);numeric=np.zeros_like(w)
  for j in range(len(w)):
   delta=np.zeros_like(w);delta[j]=h;numeric[j]=(bce_objective_gradient(x,y,w+delta)[0]-bce_objective_gradient(x,y,w-delta)[0])/(2*h)
  np.testing.assert_allclose(analytic,numeric,atol=1e-7,rtol=1e-6)
