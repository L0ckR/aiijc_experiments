import unittest,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
from src.single19_openshape_gate import sample_item,item_seed,raw_geometry,encode_items,Standalone,QualityHead
from src.openshape_features import prepare_openshape_points
class RandomFPS(nn.Module):
 def __init__(self):super().__init__();self.project=nn.Linear(6,8)
 def forward(self,x):
  first=torch.randint(x.shape[-1],(1,)).item();return self.project(x[:,:,first])
class OpenShapeTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2)
 def test_sampling_chunk_equivalence_and_global_rng(self):
  rng=np.random.default_rng(12);v=rng.normal(size=(120,3));f=rng.integers(0,120,size=(70001,3));state=np.random.get_state();a=sample_item(v,f,'one',10000)
  b=prepare_openshape_points(v,f,10000,item_seed('one'));np.testing.assert_array_equal(a,b)
  np.testing.assert_array_equal(np.random.get_state()[1],state[1]);self.assertEqual(a.shape,(6,10000));np.testing.assert_array_equal(a[3:],np.full((3,10000),.4,np.float32))
 def test_fps_seed_order_batch_and_model_seed_invariance(self):
  torch.manual_seed(1);encoder=RandomFPS();x=torch.arange(3*6*128,dtype=torch.float32).reshape(3,6,128);seeds=[item_seed(str(i)) for i in range(3)]
  torch.manual_seed(42);state=torch.random.get_rng_state().clone();a=encode_items(encoder,x,seeds);torch.testing.assert_close(state,torch.random.get_rng_state(),rtol=0,atol=0)
  torch.manual_seed(43);b=encode_items(encoder,x[[2,0,1]],[seeds[i] for i in [2,0,1]])[[1,2,0]];torch.testing.assert_close(a,b,rtol=0,atol=0)
  singles=torch.cat([encode_items(encoder,x[i:i+1],seeds[i:i+1]) for i in range(3)]);torch.testing.assert_close(a,singles,rtol=0,atol=0)
 def test_candidate_gradients_control_invariance(self):
  for adapt in [False,True]:
   model=Standalone(RandomFPS(),QualityHead(8),adapt);model.train();before=model.encoder.project.weight.detach().clone()
   opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-3)
   loss=model(torch.randn(2,6,64),torch.randn(2,6),[12,17]).square().mean();loss.backward();opt.step()
   self.assertEqual(not torch.equal(before,model.encoder.project.weight),adapt)
 def test_raw_geometry_preserves_scale_translation(self):
  v=np.array([[0.,0,0],[2,4,6]]);np.testing.assert_array_equal(raw_geometry(v),[1,2,3,2,4,6]);np.testing.assert_array_equal(raw_geometry(v+10),[11,12,13,2,4,6])
 def test_real_support_fps_per_item_is_fixed(self):
  sys.path.insert(0,'/tmp/openshape_demo_support')
  from openshape.pointnet_util import farthest_point_sample
  import openshape.pointnet_util as p;p.dgl=None
  class FPS(nn.Module):
   def forward(self,x):return farthest_point_sample(x[:,:3].transpose(1,2),16).float()
  x=torch.randn(2,6,128);seeds=[item_seed('a'),item_seed('b')]
  torch.manual_seed(42);a=encode_items(FPS(),x,seeds)
  torch.manual_seed(43);b=encode_items(FPS(),x.flip(0),seeds[::-1]).flip(0);torch.testing.assert_close(a,b,rtol=0,atol=0)
