import unittest
import numpy as np
import torch
from src.frozen_view_head import FrozenViewHead
from src.single19_visual_geometry_aux import VisualGeometryAux,fit_targets
class TestGeometryAux(unittest.TestCase):
 def test_train_only_transform(self):
  a=np.array([[1,2,3,4],[2,np.nan,4,5],[10,20,30,40.]])
  t,s=fit_targets(a,[0,1]);a[2]=1e9;u,r=fit_targets(a,[0,1])
  for k in s:np.testing.assert_array_equal(s[k],r[k])
  np.testing.assert_array_equal(t[:2],u[:2]);self.assertTrue(np.isfinite(t).all())
 def test_zero_step_rng_and_primary_exact(self):
  torch.set_num_threads(2);torch.manual_seed(42);base=FrozenViewHead(12,8);expected=torch.get_rng_state()
  torch.manual_seed(42);aux=VisualGeometryAux(12,8);self.assertTrue(torch.equal(expected,torch.get_rng_state()))
  x=torch.randn(4,6,12);g=torch.randn(4,8);y=torch.rand(4,11);z=torch.rand(4,4);state=torch.get_rng_state()
  a=torch.optim.AdamW(base.parameters(),lr=.001);b=torch.optim.AdamW(aux.parameters(),lr=.001)
  a.zero_grad();p=base(x,g);torch.nn.functional.binary_cross_entropy_with_logits(p,y).backward();a.step();after=torch.get_rng_state()
  torch.set_rng_state(state);b.zero_grad();q,reg=aux(x,g,True);(torch.nn.functional.binary_cross_entropy_with_logits(q,y)+0*torch.nn.functional.smooth_l1_loss(reg,z)).backward();b.step()
  self.assertTrue(torch.equal(p,q));self.assertTrue(torch.equal(after,torch.get_rng_state()))
  for k,v in base.state_dict().items():self.assertTrue(torch.equal(v,aux.state_dict()[k]),k)
 def test_visual_only_shared_gradient(self):
  m=VisualGeometryAux(12,8).eval();x=torch.randn(4,6,12);g=torch.randn(4,8)
  _,a=m(x,g,True);_,b=m(x,g*8,True);self.assertTrue(torch.equal(a,b))
  a.sum().backward();self.assertGreater(float(m.project[1].weight.grad.norm()),0);self.assertIsNone(m.geometry[1].weight.grad)
if __name__=='__main__':unittest.main()
