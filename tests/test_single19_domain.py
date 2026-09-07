import unittest
import torch
from torch import nn
from src.single19_domain import patchify,replace_masked_embeddings,sample_patch_mask,reconstruction_loss,DomainLearner

class TinyPatch(nn.Module):
 def __init__(self):super().__init__();self.proj=nn.Conv2d(3,8,2,stride=2)
 def forward(self,x):return self.proj(x).flatten(2).transpose(1,2)
class TinyBackbone(nn.Module):
 def __init__(self):
  super().__init__();self.num_features=8;self.num_prefix_tokens=1;self.patch_embed=TinyPatch();self.cls_token=nn.Parameter(torch.zeros(1,1,8));self.pos_embed=nn.Parameter(torch.randn(1,5,8)*.01)
  self.patch_drop=nn.Identity();self.norm_pre=nn.Identity();self.norm=nn.LayerNorm(8)
  self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(8,2,16,dropout=0,batch_first=True) for _ in range(3)])
 def _pos_embed(self,x):return torch.cat([self.cls_token.expand(len(x),-1,-1),x],1)+self.pos_embed

class DomainTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2);torch.manual_seed(42)
 def test_patchify_raster(self):
  x=torch.arange(16.).reshape(1,1,4,4);actual=patchify(x,2)[0,:,:,0]
  torch.testing.assert_close(actual,torch.tensor([[0.,1.,4.,5.],[2.,3.,6.,7.],[8.,9.,12.,13.],[10.,11.,14.,15.]]))
 def test_mask_reproducibility_and_empty_foreground(self):
  occ=torch.tensor([[0.,0.,1.,1.],[0.,0.,0.,0.]])
  a=sample_patch_mask(occ,generator=torch.Generator().manual_seed(2));b=sample_patch_mask(occ,generator=torch.Generator().manual_seed(2));torch.testing.assert_close(a,b)
  self.assertTrue(torch.equal(a.sum(1),torch.tensor([2,2])))
  with self.assertRaises(ValueError):sample_patch_mask(occ,ratio=0)
 def test_raw_masked_pixels_cannot_leak_into_encoder(self):
  m=DomainLearner(TinyBackbone(),early_blocks=1,patch_size=2).eval();x=torch.randn(1,3,4,4);mask=torch.tensor([[True,False,False,False]])
  changed=x.clone();changed[:,:,:2,:2]+=50
  torch.testing.assert_close(m.encoder_input(x,mask),m.encoder_input(changed,mask),rtol=0,atol=0)
  self.assertFalse(torch.equal(m.encoder_input(x,torch.zeros_like(mask)),m.encoder_input(changed,torch.zeros_like(mask))))
 def test_masked_foreground_only_loss(self):
  rgb=torch.ones(1,3,4,4)*.5;rgb[:,2]=1;fg=torch.ones(1,1,4,4);mask=torch.tensor([[True,False,False,False]])
  p=torch.randn(1,4,4,4,requires_grad=True);a,_=reconstruction_loss(p,rgb,fg,mask,2)
  changed=rgb.clone();changed[:,:,2:]=0;b,_=reconstruction_loss(p,changed,fg,mask,2);torch.testing.assert_close(a,b)
  a.backward();self.assertEqual(p.grad[:,1:].abs().sum().item(),0)
 def test_all_white_angular_is_differentiable_zero(self):
  p=torch.zeros(1,4,4,4,requires_grad=True);rgb=torch.ones(1,3,4,4);fg=torch.zeros(1,1,4,4);mask=torch.ones(1,4,dtype=torch.bool)
  loss,info=reconstruction_loss(p,rgb,fg,mask,2);self.assertEqual(info['angular'].item(),0);loss.backward();self.assertTrue(torch.isfinite(p.grad).all())
 def test_early_update_through_frozen_later_blocks(self):
  m=DomainLearner(TinyBackbone(),early_blocks=1,patch_size=2,checkpointing=True).train();x=torch.randn(2,3,4,4);mask=torch.tensor([[True,False,False,False],[False,False,True,False]])
  patch_before=m.backbone.patch_embed.proj.weight.detach().clone();early=next(m.backbone.blocks[0].parameters());early_before=early.detach().clone();last=next(m.backbone.blocks[-1].parameters());last_before=last.detach().clone()
  opt=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=.01);prediction=m(x,mask);rgb=torch.rand(2,3,4,4);fg=torch.ones(2,1,4,4);loss,_=reconstruction_loss(prediction,rgb,fg,mask,2);loss.backward();opt.step()
  self.assertTrue(torch.isfinite(m.backbone.patch_embed.proj.weight.grad).all());self.assertGreater(m.backbone.patch_embed.proj.weight.grad.abs().sum(),0)
  self.assertFalse(torch.equal(patch_before,m.backbone.patch_embed.proj.weight));self.assertFalse(torch.equal(early_before,early));self.assertTrue(torch.equal(last_before,last));self.assertIsNone(last.grad)
