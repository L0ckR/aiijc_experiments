import unittest
from unittest.mock import patch
import torch
from torch import nn
from src.dino_stat_net import DinoStatNet
from scripts.finetune_dinov2 import execution_epochs

class TinyPool(nn.Module):
 def __init__(self):
  super().__init__();self.latent=nn.Parameter(torch.randn(1,1,8)*.01);self.q=nn.Linear(8,8);self.kv=nn.Linear(8,16);self.proj=nn.Linear(8,8)
 def forward(self,x):
  q=self.q(self.latent).expand(len(x),-1,-1);k,v=self.kv(x).chunk(2,-1);attention=(q@k.transpose(-2,-1)/8**.5).softmax(-1)
  return self.proj(attention@v).squeeze(1)
class TinySiglip(nn.Module):
 num_features=8;num_prefix_tokens=0
 def __init__(self):
  super().__init__();self.patch_embed=nn.Conv2d(3,8,2,stride=2);self.blocks=nn.ModuleList([nn.Linear(8,8) for _ in range(4)]);self.norm=nn.LayerNorm(8);self.attn_pool=TinyPool()
 def forward_features(self,x):
  t=self.patch_embed(x).flatten(2).transpose(1,2)
  for b in self.blocks:t=torch.nn.functional.gelu(b(t))
  return self.norm(t)
 def forward_head(self,tokens,pre_logits=True):return self.attn_pool(tokens)

class PoolTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2);torch.manual_seed(42)
 def make(self,enabled,blocks=2):
  with patch('src.dino_stat_net.timm.create_model',side_effect=lambda *a,**k:TinySiglip()):return DinoStatNet(5,pretrained=False,unfreeze_blocks=blocks,unfreeze_pool=enabled)
 def test_default_predictions_and_state_unchanged(self):
  torch.manual_seed(42);a=self.make(False).eval();torch.manual_seed(42);b=self.make(True).eval()
  self.assertEqual(set(a.state_dict()),set(b.state_dict()))
  for name,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[name],rtol=0,atol=0)
  x=torch.randn(2,6,3,8,8);g=torch.randn(2,5);torch.testing.assert_close(a(x,g),b(x,g),rtol=0,atol=0)
  self.assertTrue(all(not p.requires_grad for p in a.backbone.attn_pool.parameters()))
 def test_pool_gradients_and_exact_frozen_parameters(self):
  m=self.make(True);frozen={n:p.detach().clone() for n,p in m.backbone.named_parameters() if not p.requires_grad};before=m.backbone.attn_pool.latent.detach().clone();opt=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=.1)
  loss=m(torch.randn(2,6,3,8,8),torch.randn(2,5)).square().mean();loss.backward()
  for p in m.backbone.attn_pool.parameters():self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())
  self.assertGreater(m.backbone.attn_pool.latent.grad.abs().sum(),0);opt.step();self.assertFalse(torch.equal(before,m.backbone.attn_pool.latent))
  for n,p in m.backbone.named_parameters():
   if n in frozen:self.assertIsNone(p.grad);torch.testing.assert_close(p,frozen[n],rtol=0,atol=0)
   else:self.assertTrue(n.startswith(('blocks.2.','blocks.3.','norm.','attn_pool.')))
 def test_pool_only_keeps_every_block_and_norm_frozen(self):
  m=self.make(True,blocks=0)
  names=[n for n,p in m.backbone.named_parameters() if p.requires_grad]
  self.assertTrue(names);self.assertTrue(all(n.startswith('attn_pool.') for n in names))
  frozen={n:p.detach().clone() for n,p in m.backbone.named_parameters() if not p.requires_grad}
  before=m.backbone.attn_pool.latent.detach().clone();head_before=m.head.class_weight.detach().clone()
  opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-3)
  for _ in range(2):
   opt.zero_grad(set_to_none=True);loss=m(torch.randn(2,6,3,8,8),torch.randn(2,5)).square().mean();loss.backward()
   self.assertTrue(torch.isfinite(loss));opt.step()
  self.assertFalse(torch.equal(before,m.backbone.attn_pool.latent));self.assertFalse(torch.equal(head_before,m.head.class_weight))
  for n,p in m.backbone.named_parameters():
   if n in frozen:self.assertIsNone(p.grad);torch.testing.assert_close(p,frozen[n],rtol=0,atol=0)
  self.assertTrue(all(not p.requires_grad for p in m.backbone.norm.parameters()))
 def test_unsupported_cls_backbone_rejected(self):
  backbone=TinySiglip();backbone.num_prefix_tokens=1
  with patch('src.dino_stat_net.timm.create_model',return_value=backbone):
   with self.assertRaises(ValueError):DinoStatNet(5,pretrained=False,unfreeze_pool=True)
 def test_budget_preserves_three_epoch_scheduler(self):
  self.assertEqual(execution_epochs(3),3);self.assertEqual(execution_epochs(3,1),1)
  for x in [0,4]:
   with self.assertRaises(ValueError):execution_epochs(3,x)
  a=torch.nn.Parameter(torch.tensor(0.));b=torch.nn.Parameter(torch.tensor(0.));oa=torch.optim.SGD([a],lr=1e-5);ob=torch.optim.SGD([b],lr=1e-5)
  sa=torch.optim.lr_scheduler.CosineAnnealingLR(oa,3);sb=torch.optim.lr_scheduler.CosineAnnealingLR(ob,3)
  oa.step();ob.step();sa.step();sb.step();self.assertEqual(sa.get_last_lr(),sb.get_last_lr());self.assertEqual(sa.T_max,3)
