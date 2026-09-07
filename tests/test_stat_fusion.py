import unittest
from unittest.mock import patch
import torch
from torch import nn
from src.model import MultiViewNet


class DummyBackbone(nn.Module):
    num_features=8
    def forward(self,x):
        return x.mean((1,2,3))[:,None].expand(-1,8)


class FusionTest(unittest.TestCase):
    @patch('src.model.timm.create_model',side_effect=lambda *a,**k:DummyBackbone())
    def test_zero_residual_matches_checkpoint_and_receives_gradient(self,unused):
        old=MultiViewNet(5,11,pretrained=False).eval()
        new=MultiViewNet(5,11,pretrained=False,stat_dim=7).eval()
        missing,extra=new.load_state_dict(old.state_dict(),strict=False)
        self.assertTrue(all(k.startswith('stat_encoder.') for k in missing));self.assertFalse(extra)
        images=torch.randn(2,6,3,8,8);geom=torch.randn(2,5);stat=torch.randn(2,7)
        expected=old(images,geom);actual=new(images,torch.cat([geom,stat],1))
        torch.testing.assert_close(expected,actual)
        actual.sum().backward()
        self.assertGreater(new.stat_encoder[-1].weight.grad.abs().sum().item(),0)
