import unittest
import torch
from torch import nn
from src.spatial_visual_lora import SpatialVisualLoRANet
class Backbone(nn.Module):
 def __init__(self):
  super().__init__();self.patch_embed=lambda x:x.flatten(2).transpose(1,2);self.norm_pre=nn.Identity();self.patch_drop=nn.Identity();self.blocks=nn.ModuleList([nn.Linear(3,3)]);self.norm=nn.Identity()
 def _pos_embed(self,x):return x
 def forward_head(self,x,pre_logits=True):return x.mean(1)
class Head(nn.Module):
 def __init__(self):super().__init__();self.weight=nn.Parameter(torch.ones(1))
 def forward(self,g,geometry,dense,occupancy):return (g.mean((1,2))+dense.mean((1,2,3))+geometry.mean(1))*self.weight
class SpatialTests(unittest.TestCase):
 def test_frozen_and_trainable_equal_forward_different_gradients(self):
  torch.manual_seed(42);backbone=Backbone();model=SpatialVisualLoRANet(backbone,Head());images=torch.rand(2,6,3,8,8)*2-1;geometry=torch.ones(2,3)
  backbone.requires_grad_(False);a=model(images,geometry);a.sum().backward();self.assertIsNone(backbone.blocks[0].weight.grad)
  backbone.requires_grad_(True);model.zero_grad();b=model(images,geometry);b.sum().backward();torch.testing.assert_close(a,b);self.assertGreater(float(backbone.blocks[0].weight.grad.abs().sum()),0)
 def test_empty_foreground_finite(self):
  model=SpatialVisualLoRANet(Backbone(),Head());y=model(torch.ones(1,6,3,8,8),torch.ones(1,3));self.assertTrue(torch.isfinite(y).all())
if __name__=='__main__':unittest.main()
