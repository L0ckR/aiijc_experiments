import unittest,tempfile,json
from pathlib import Path
import torch
from scripts.single19_eva_compact import descriptor_tokens,enable_adaptation,auxiliary_parameter,transform_config,matched_head,validate_split,validate_weights,SPECS,verify_artifacts,ARTIFACT_NAMES
class EVATests(unittest.TestCase):
 def test_cls_excluded_from_patch_mean_and_pooled_preserved(self):
  class Model:
   num_prefix_tokens=1
   def forward_head(self,tokens,pre_logits):return tokens[:,0]*2
  x=torch.arange(12.).reshape(1,3,4);out=descriptor_tokens(Model(),x);torch.testing.assert_close(out[:,:4],x[:,0]*2);torch.testing.assert_close(out[:,4:],x[:,1:].mean(1))
 def test_same_shared_head_rng(self):
  torch.manual_seed(123);state=torch.random.get_rng_state();a=matched_head(2048,6,42);b=matched_head(2304,6,42);self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
  for name,x in a.state_dict().items():
   y=b.state_dict()[name]
   if x.shape==y.shape:self.assertTrue(torch.equal(x,y),name)
 def test_native_norms_same448_no_flip(self):
  self.assertEqual(transform_config('eva_l')['size'],448);self.assertEqual(transform_config('so400m')['size'],448);self.assertNotEqual(transform_config('eva_l')['mean'],transform_config('so400m')['mean'])
 def test_actual_eva_architecture_meta_shape_and_trainability(self):
  import timm
  with torch.device('meta'):
   model=timm.create_model(SPECS['eva_l'][0],pretrained=False,num_classes=0,img_size=448);enable_adaptation(model);tokens=model.forward_features(torch.empty(6,3,448,448));out=descriptor_tokens(model,tokens)
  self.assertEqual(tuple(tokens.shape),(6,1025,1024));self.assertEqual(tuple(out.shape),(6,2048));self.assertTrue(auxiliary_parameter(model).requires_grad)
  self.assertFalse(next(model.patch_embed.parameters()).requires_grad);self.assertFalse(next(model.blocks[-5].parameters()).requires_grad);self.assertTrue(next(model.blocks[-4].parameters()).requires_grad)
 def test_real_small_eva_gradient_freezes_early_blocks(self):
  from timm.models.eva import Eva
  torch.manual_seed(42);model=Eva(img_size=28,patch_size=14,embed_dim=32,depth=6,num_heads=4,num_classes=0,global_pool='avg');enable_adaptation(model);model.eval();before=next(model.blocks[0].parameters()).detach().clone();opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.01)
  output=descriptor_tokens(model,model.forward_features(torch.randn(2,3,28,28)));output.square().mean().backward();last=next(model.blocks[-1].parameters());self.assertTrue(torch.isfinite(last.grad).all());self.assertGreater(float(last.grad.abs().sum()),0);opt.step();self.assertTrue(torch.equal(before,next(model.blocks[0].parameters())))
 def test_unpinned_weights_and_missing_artifacts_rejected(self):
  with self.assertRaises(ValueError):validate_weights('/tmp/model.safetensors','eva_l')
  with tempfile.TemporaryDirectory() as p:
   with self.assertRaises(ValueError):verify_artifacts(Path(p),{'complete':True,'files':{}})

 def test_siglip448_interpolated_control_meta_shape(self):
  import timm
  with torch.device('meta'):
   model=timm.create_model(SPECS['so400m'][0],pretrained=False,num_classes=0,img_size=448);enable_adaptation(model);tokens=model.forward_features(torch.empty(6,3,448,448));out=descriptor_tokens(model,tokens)
  self.assertEqual(tuple(tokens.shape),(6,784,1152));self.assertEqual(tuple(out.shape),(6,2304));self.assertTrue(auxiliary_parameter(model).requires_grad)
