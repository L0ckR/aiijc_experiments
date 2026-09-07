import unittest,numpy as np,torch
from src.single19_uni3d_grouping import fps_indices,group_cpu

def scalar_kernel(points,count):
 n=len(points);threads=min(512,1<<(n.bit_length()-1));temp=np.full(n,1e10,np.float32);out=[0]
 for _ in range(1,count):
  winners=[];best_values=[]
  for thread in range(threads):
   best=np.float32(-1);index=0
   for k in range(thread,n,threads):
    x,y,z=points[k]
    if (x*x+y*y)+z*z<=np.float32(.001):continue
    dx,dy,dz=points[k]-points[out[-1]];d=(dx*dx+dy*dy)+dz*dz;temp[k]=min(d,temp[k])
    if temp[k]>best:best=temp[k];index=k
   winners.append(index);best_values.append(best)
  width=threads//2
  while width:
   for k in range(width):
    if best_values[k+width]>best_values[k]:best_values[k]=best_values[k+width];winners[k]=winners[k+width]
   width//=2
  out.append(winners[0])
 return np.array(out)
class GroupTests(unittest.TestCase):
 def test_vectorized_matches_scalar_kernel_source(self):
  rng=np.random.default_rng(42)
  for n in [1,7,31,513,1027]:
   x=rng.normal(size=(n,3)).astype(np.float32);np.testing.assert_array_equal(fps_indices(x,min(n,12)),scalar_kernel(x,min(n,12)))
 def test_origin_skip_and_tie_tree(self):
  x=np.zeros((513,3),np.float32);x[1]=[1,0,0];x[256]=[-1,0,0]
  # Half-tree tie keeps lane256 over lane1; generic lowest-index argmax differs.
  np.testing.assert_array_equal(fps_indices(x,3),[0,256,1])
  np.testing.assert_array_equal(fps_indices(np.zeros((5,3),np.float32),4),[0]*4)
 def test_no_rng_and_batch_order_changes(self):
  torch.manual_seed(3);x=torch.randn(2,80,6);state=torch.random.get_rng_state();a=group_cpu(x,16,8);self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
  torch.manual_seed(43);b=group_cpu(x.flip(0),16,8)
  for first,second in zip(a,b):self.assertTrue(torch.equal(first,second.flip(0)))
 def test_shape_gradient_and_neighbor_features(self):
  x=torch.randn(1,80,6,requires_grad=True);n,c,f,ci,ni=group_cpu(x,16,8)
  self.assertEqual(tuple(f.shape),(1,16,8,6));torch.testing.assert_close(f[...,:3]+c.unsqueeze(2),x[:,:,:3][torch.arange(1)[:,None,None],ni])
  f.square().sum().backward();self.assertTrue(torch.isfinite(x.grad).all());self.assertGreater(float(x.grad.abs().sum()),0)
 def test_invalid_input(self):
  for x in [np.zeros((0,3),np.float32),np.full((3,3),np.nan,np.float32),np.zeros((3,3),np.float64)]:
   with self.assertRaises(ValueError):fps_indices(x,1)
