import importlib.util
import unittest
from pathlib import Path
import torch
spec=importlib.util.spec_from_file_location('reflection_control',Path('scripts/convnext_reflection_controlled.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class ReflectionControlTests(unittest.TestCase):
 def test_pixel_normalized_equivalence(self):
  x=torch.tensor([[[255,244,40],[245,255,128]],[[255,255,200],[245,255,0]],[[255,255,100],[245,255,100]]],dtype=torch.uint8)
  mean=torch.tensor(m.IMAGENET_MEAN)[:,None,None];std=torch.tensor(m.IMAGENET_STD)[:,None,None]
  normal=(x.float()/255-mean)/std
  for mode in m.MODES:
   expected=(m.reflect_pixels(x,mode).float()/255-mean)/std
   actual=m.flip_normalized_normal_maps(normal[None,None],mode)[0,0]
   torch.testing.assert_close(expected,actual,rtol=0,atol=1e-6)
 def test_coin_schedule_paired_and_epoch_sensitive(self):
  a=[m.reflection_coin(42,0,i,j) for i in range(16) for j in range(6)]
  self.assertEqual(a,[m.reflection_coin(42,0,i,j) for i in range(16) for j in range(6)])
  self.assertNotEqual(a,[m.reflection_coin(42,1,i,j) for i in range(16) for j in range(6)])
 def test_pretrained_strict_cpu(self):
  import json
  c=json.loads(Path('experiments/image_backbones/reports/20260908_convnext_reflection_resource_r01/config.json').read_text())
  state=m.load_file(c['weight_path']);self.assertEqual({k for k in state if k.startswith('head.fc.')},{'head.fc.weight','head.fc.bias'})
  state={k:v for k,v in state.items() if not k.startswith('head.fc.')}
  torch.set_num_threads(2)
  net=m.MultiViewNet(10,11,backbone=c['backbone'],pretrained=False)
  net.backbone.load_state_dict(state,strict=True)
if __name__=='__main__':unittest.main()
