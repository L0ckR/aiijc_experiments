import unittest
import torch
from src.single19_dense import pool_spatial_tokens,SingleDenseHead
from scripts.extract_dinov2_views import view_descriptor

class DenseTest(unittest.TestCase):
 def test_raster_order_and_empty_cells(self):
  t=torch.arange(16.).reshape(1,16,1);mask=torch.ones(1,1,4,4)
  a,m=pool_spatial_tokens(t,mask,2);torch.testing.assert_close(a[0,:,0],torch.tensor([2.5,4.5,10.5,12.5]))
  mask[:,:,0:2,0:2]=0;a,m=pool_spatial_tokens(t,mask,2);self.assertEqual(a[0,0,0],0);self.assertEqual(m[0,0],0);self.assertTrue(torch.isfinite(a).all())
 def test_mask_weights_and_invalid_shape(self):
  t=torch.arange(16.).reshape(1,16,1);mask=torch.zeros(1,1,4,4);mask[:,:,0,0]=1;a,m=pool_spatial_tokens(t,mask,2)
  self.assertEqual(a[0,0,0],0);self.assertEqual(m[0,0],.25)
  with self.assertRaises(ValueError):pool_spatial_tokens(torch.ones(1,15,1),mask,2)
 def test_global_descriptor_prefix_and_no_prefix(self):
  class Model:
   num_prefix_tokens=0
   def forward_head(self,t,pre_logits=True):return t[:,1]*2
  t=torch.arange(24.).reshape(2,3,4);m=Model();a=view_descriptor(m,t)
  torch.testing.assert_close(a,torch.cat([t[:,1]*2,t.mean(1)],1));m.num_prefix_tokens=1
  torch.testing.assert_close(view_descriptor(m,t),torch.cat([t[:,0],t[:,1:].mean(1)],1))
 def test_blank_control_and_gradients(self):
  torch.set_num_threads(2);torch.manual_seed(42);m=SingleDenseHead(12,5,7,grid=2,width=8).eval()
  v=torch.randn(2,6,12);g=torch.randn(2,5);d=torch.randn(2,6,4,7);o=torch.rand(2,6,4)
  a=m(v,g,d,o,True);b=m(v,g,d*3,1-o,True);torch.testing.assert_close(a,b,rtol=0,atol=0)
  c=m(v,g,d,torch.zeros_like(o));self.assertTrue(torch.isfinite(c).all())
  out=m(v,g,d,o);self.assertEqual(out.shape,(2,11));out.square().mean().backward()
  self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
  self.assertGreater(m.project[1].weight.grad.abs().sum().item(),0)
 def test_exact_id_alignment(self):
  from src.single19_dense import align_fixed_ids
  self.assertEqual(align_fixed_ids(['c','a','b'],[['a'],['b'],['c']]),[[1],[2],[0]])
  for ids,parts in [(['a','a'],[['a'],[],[]]),(['a','b'],[['a'],[],[]]),(['a','b'],[['a'],['a'],['b']])]:
   with self.assertRaises(ValueError):align_fixed_ids(ids,parts)
