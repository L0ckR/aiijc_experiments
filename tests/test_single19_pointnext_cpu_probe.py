import unittest,torch
from scripts.single19_pointnext_cpu_probe import cpu_fps,cpu_radius
class CPUReferenceTests(unittest.TestCase):
 def test_fixed_fps_batch_boundary(self):
  points=torch.tensor([[0.,0,0],[1.,0,0],[2.,0,0],[0.,0,0],[0.,3,0],[0.,4,0]])
  batch=torch.tensor([0,0,0,1,1,1]);state=torch.random.get_rng_state();self.assertEqual(cpu_fps(points,batch,.5).tolist(),[0,2,3,5]);self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
 def test_radius_does_not_cross_objects_and_fixed_limit(self):
  x=torch.zeros(4,3);b=torch.tensor([0,0,1,1]);row,col=cpu_radius(x,x[::2],1,b,torch.tensor([0,1]),1);self.assertEqual(row.tolist(),[0,1]);self.assertEqual(col.tolist(),[0,2])
