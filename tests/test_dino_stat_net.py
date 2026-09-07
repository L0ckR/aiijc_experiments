import unittest
from unittest.mock import patch
import torch
from torch import nn
from src.dino_stat_net import DinoStatNet


class FakeDino(nn.Module):
    num_features=8
    num_prefix_tokens=1
    def __init__(self):
        super().__init__();self.blocks=nn.ModuleList([nn.Linear(8,8) for _ in range(4)]);self.norm=nn.LayerNorm(8)
    def forward_features(self,x):
        t=x.mean((1,2,3))[:,None,None].expand(-1,5,8)
        for b in self.blocks:t=b(t)
        return self.norm(t)


class DinoTrainingTest(unittest.TestCase):
    @patch('src.dino_stat_net.timm.create_model',side_effect=lambda *a,**k:FakeDino())
    def test_clip_uses_reviewed_pinned_revision(self,factory):
        from src.pretrained_policy import PINNED_REVISIONS
        name='vit_large_patch14_clip_224.openai'
        DinoStatNet(5,pretrained=False,backbone=name)
        self.assertEqual(factory.call_args.kwargs['pretrained_cfg_overlay'],
                         {'hf_hub_id':f'timm/{name}@{PINNED_REVISIONS[name]}'})

    @patch('src.dino_stat_net.timm.create_model',side_effect=lambda *a,**k:FakeDino())
    def test_all_requested_blocks_receive_finite_gradients(self,unused):
        m=DinoStatNet(5,pretrained=False,unfreeze_blocks=4)
        m(torch.randn(2,6,3,8,8),torch.randn(2,5)).sum().backward()
        for block in m.backbone.blocks:
            self.assertIsNotNone(block.weight.grad)
            self.assertTrue(torch.isfinite(block.weight.grad).all())
            self.assertGreater(block.weight.grad.abs().sum().item(),0)

    def test_register_tokens_excluded_from_patch_mean(self):
        backbone=FakeDino();backbone.num_prefix_tokens=5
        backbone.forward_features=lambda x:torch.arange(9*8,dtype=x.dtype).reshape(1,9,8).expand(len(x),-1,-1)
        with patch('src.dino_stat_net.timm.create_model',return_value=backbone):
            model=DinoStatNet(5,pretrained=False)
        seen=[]
        hook=model.head.register_forward_pre_hook(lambda module,args:seen.append(args[0]))
        x=torch.randn(2,6,3,8,8);model(x,torch.randn(2,5));hook.remove()
        tokens=backbone.forward_features(x.flatten(0,1))
        expected=torch.cat([tokens[:,0],tokens[:,5:].mean(1)],1).half().float().reshape(2,6,16)
        torch.testing.assert_close(seen[0],expected)

    def test_no_cls_encoder_uses_pretrained_pooling_and_all_patches(self):
        backbone=FakeDino();backbone.num_prefix_tokens=0
        backbone.forward_head=lambda tokens,pre_logits:tokens.mean(1)*2
        with patch('src.dino_stat_net.timm.create_model',return_value=backbone):
            model=DinoStatNet(5,pretrained=False,unfreeze_blocks=2)
        images=torch.randn(2,6,3,8,8);geometry=torch.randn(2,5)
        observed=[]
        handle=model.head.register_forward_pre_hook(lambda module,args:observed.append(args[0]))
        output=model(images,geometry);handle.remove()
        tokens=backbone.forward_features(images.flatten(0,1))
        expected=torch.cat([2*tokens.mean(1),tokens.mean(1)],1).half().float().reshape(2,6,16)
        torch.testing.assert_close(observed[0],expected)
        output.sum().backward()
        self.assertGreater(backbone.blocks[-1].weight.grad.abs().sum().item(),0)

    @patch('src.dino_stat_net.timm.create_model',side_effect=lambda *a,**k:FakeDino())
    def test_only_requested_blocks_receive_gradients(self,unused):
        m=DinoStatNet(5,pretrained=False,unfreeze_blocks=2)
        y=m(torch.randn(2,6,3,8,8),torch.randn(2,5))
        self.assertEqual(y.shape,(2,11));y.sum().backward()
        self.assertIsNone(m.backbone.blocks[0].weight.grad)
        self.assertGreater(m.backbone.blocks[-1].weight.grad.abs().sum().item(),0)
        self.assertGreater(m.head.class_weight.grad.abs().sum().item(),0)
