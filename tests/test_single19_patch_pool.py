import unittest
from unittest.mock import patch
from pathlib import Path
import torch
from torch import nn
from timm.models.vision_transformer import VisionTransformer
from safetensors import safe_open
from src.single19_patch_pool import PatchPoolNet

B='vit_so400m_patch16_siglip_384.v2_webli'
class PatchPoolTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2);torch.manual_seed(42)
 def make(self,enabled):
  def factory(*a,**k):
   return VisionTransformer(img_size=32,patch_size=16,embed_dim=16,depth=2,num_heads=2,num_classes=0,class_token=False,global_pool='map')
  with patch('src.dino_stat_net.timm.create_model',side_effect=factory):
   return PatchPoolNet(5,image_size=32,backbone=B,pretrained=False,unfreeze_blocks=0,unfreeze_pool=True,unfreeze_patch_embed=enabled)
 def test_default_state_logits_rng_and_candidate_gradient(self):
  torch.manual_seed(42);control=self.make(False).eval()
  torch.manual_seed(42);candidate=self.make(True).eval()
  for n,p in control.state_dict().items():torch.testing.assert_close(p,candidate.state_dict()[n],rtol=0,atol=0)
  x=torch.randn(2,6,3,32,32);g=torch.randn(2,5)
  torch.testing.assert_close(control(x,g),candidate(x,g),rtol=0,atol=0)
  frozen={n:p.detach().clone() for n,p in candidate.backbone.named_parameters() if not p.requires_grad}
  before=candidate.backbone.patch_embed.proj.weight.detach().clone()
  opt=torch.optim.AdamW([p for p in candidate.parameters() if p.requires_grad],lr=1e-4)
  loss=candidate(x,g).square().mean();loss.backward()
  grad=candidate.backbone.patch_embed.proj.weight.grad
  self.assertIsNotNone(grad);self.assertTrue(torch.isfinite(grad).all());self.assertGreater(grad.abs().sum(),0)
  opt.step();self.assertFalse(torch.equal(before,candidate.backbone.patch_embed.proj.weight))
  for n,p in candidate.backbone.named_parameters():
   if n in frozen:self.assertIsNone(p.grad);torch.testing.assert_close(p,frozen[n],rtol=0,atol=0)
   else:self.assertTrue(n.startswith(('patch_embed.proj.','attn_pool.')))
  self.assertTrue(all(not p.requires_grad for p in candidate.backbone.blocks.parameters()))
  self.assertTrue(all(not p.requires_grad for p in candidate.backbone.norm.parameters()))
 def test_reject_trainable_blocks(self):
  with patch('src.dino_stat_net.timm.create_model',return_value=self.make(False).backbone):
   with self.assertRaises(ValueError):PatchPoolNet(5,backbone=B,unfreeze_blocks=1,unfreeze_pool=True,unfreeze_patch_embed=True)
 def test_real_pinned_projection_cpu_gradient(self):
  fpath=Path.home()/'.cache/huggingface/hub'/('models--timm--'+B)/'snapshots/5269a45a3c4b03a8efae511eac9bcacdf4bf55e9/model.safetensors'
  proj=nn.Conv2d(3,1152,16,stride=16)
  with safe_open(fpath,framework='pt',device='cpu') as f:proj.load_state_dict({k:f.get_tensor('patch_embed.proj.'+k) for k in ['weight','bias']})
  # Real projection, small synthetic frozen downstream path; full-block path above.
  frozen=nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,8)).requires_grad_(False)
  snapshot={n:p.detach().clone() for n,p in frozen.named_parameters()};before=proj.weight.detach().clone()
  opt=torch.optim.AdamW(proj.parameters(),lr=1e-5)
  loss=frozen(proj(torch.randn(1,3,32,32)).flatten(2).transpose(1,2)).square().mean();loss.backward()
  self.assertTrue(torch.isfinite(proj.weight.grad).all());self.assertGreater(proj.weight.grad.abs().sum(),0);opt.step()
  self.assertFalse(torch.equal(before,proj.weight))
  for n,p in frozen.named_parameters():self.assertIsNone(p.grad);torch.testing.assert_close(p,snapshot[n],rtol=0,atol=0)
