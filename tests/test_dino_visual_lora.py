import copy,unittest
import numpy as np,pandas as pd
from scripts.dino_visual_lora_screen import validate_labels
from src.config import TARGET_COLUMNS
import torch
from torch import nn
from timm.models.vision_transformer import VisionTransformer
from src.dino_visual_lora import install_visual_lora,reset_visual_lora,VisualLoRANet
from src.frozen_view_head import FrozenViewHead

class VisualLoRATests(unittest.TestCase):
    def setup_model(self):
        torch.manual_seed(7);backbone=VisionTransformer(img_size=32,patch_size=8,in_chans=3,embed_dim=32,depth=6,num_heads=4,num_classes=0,class_token=True,reg_tokens=4,global_pool='token');head=FrozenViewHead(64,8,width=16);return backbone,head
    def test_zero_adapter_preserves_original_descriptor_and_logits(self):
        backbone,head=self.setup_model();backbone.eval();head.eval();x=torch.randn(2,6,3,32,32);g=torch.randn(2,8)
        with torch.no_grad():tokens=backbone.forward_features(x.flatten(0,1));reference=head(torch.cat([tokens[:,0],tokens[:,backbone.num_prefix_tokens:].mean(1)],1).half().float().reshape(2,6,-1),g)
        install_visual_lora(backbone);reset_visual_lora(backbone,'all',42);model=VisualLoRANet(backbone,head).eval()
        with torch.no_grad():actual=model(x,g)
        torch.testing.assert_close(actual,reference,atol=0,rtol=0)
    def test_scope_and_checkpoint_gradient_to_early_adapter(self):
        backbone,head=self.setup_model();install_visual_lora(backbone);model=VisualLoRANet(backbone,head);x=torch.randn(1,6,3,32,32);g=torch.randn(1,8)
        for scope in ['last4','all']:
            reset_visual_lora(backbone,scope,42);model.zero_grad(set_to_none=True)
            for block in backbone.blocks:
                for name in ['qkv','proj']:nn.init.normal_(getattr(block.attn,name).b,std=.01)
            model.train();model(x,g).sum().backward();early=backbone.blocks[0].attn.qkv
            if scope=='all':self.assertGreater(float(early.a.grad.abs().sum()),0)
            else:self.assertIsNone(early.a.grad);self.assertFalse(early.enabled)
            for n,p in backbone.named_parameters():
                if '.base.' in n:self.assertIsNone(p.grad)
    def test_seed_reset_identical_across_scopes(self):
        backbone,_=self.setup_model();install_visual_lora(backbone);reset_visual_lora(backbone,'all',42);a=copy.deepcopy(backbone.blocks[-1].attn.qkv.a);reset_visual_lora(backbone,'last4',42);torch.testing.assert_close(a,backbone.blocks[-1].attn.qkv.a,atol=0,rtol=0)

    def test_raw_label_mismatch_and_duplicate_ids_rejected(self):
        ids=np.array(['a','b']);y=np.zeros((2,11),np.float32);frame=pd.DataFrame(y,index=ids,columns=TARGET_COLUMNS)
        validate_labels(ids,y,frame)
        changed=frame.copy();changed.iloc[1,3]=1
        with self.assertRaisesRegex(ValueError,'differ'):validate_labels(ids,y,changed)
        with self.assertRaisesRegex(ValueError,'Duplicate'):validate_labels(np.array(['a','a']),y,frame)
