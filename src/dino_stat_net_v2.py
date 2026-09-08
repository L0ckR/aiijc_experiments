"""End-to-end image/geometry model initialized from a frozen-feature probe."""
import timm
import torch
from torch import nn
from src.frozen_view_head_v2 import FrozenViewHeadV2 as FrozenViewHead
from src.pretrained_policy import PINNED_REVISIONS


class DinoStatNetV2(nn.Module):
    def __init__(self,geometry_dim,image_size=336,pretrained=True,unfreeze_blocks=4,
                 backbone='vit_base_patch14_dinov2.lvd142m',unfreeze_pool=False):
        super().__init__()
        revision=PINNED_REVISIONS.get(backbone)
        kwargs={'pretrained_cfg_overlay':{'hf_hub_id':f'timm/{backbone}@{revision}'}} if revision else {}
        self.backbone=timm.create_model(backbone,pretrained=pretrained,
                                        num_classes=0,img_size=image_size,**kwargs)
        self.head=FrozenViewHead(2*self.backbone.num_features,geometry_dim)
        if not 0<=unfreeze_blocks<=len(self.backbone.blocks):raise ValueError('Invalid number of trainable blocks')
        self.backbone.requires_grad_(False)
        if unfreeze_blocks:
            for block in self.backbone.blocks[-unfreeze_blocks:]:block.requires_grad_(True)
            self.backbone.norm.requires_grad_(True)
        if unfreeze_pool:
            pool=getattr(self.backbone,'attn_pool',None)
            if self.backbone.num_prefix_tokens!=0 or not isinstance(pool,nn.Module) or not any(True for _ in pool.parameters()):
                raise ValueError('Pool adaptation requires a used pretrained attention pool without CLS')
            pool.requires_grad_(True)

    def forward(self,images,geometry):
        batch,views=images.shape[:2]
        with torch.amp.autocast('cuda',enabled=images.is_cuda):
            tokens=self.backbone.forward_features(images.flatten(0,1))
            prefix=self.backbone.num_prefix_tokens
            pooled=tokens[:,0] if prefix else self.backbone.forward_head(tokens,pre_logits=True)
            desc=torch.cat([pooled,tokens[:,prefix:].mean(1)],1)
        # Match float16 cache precision and the original head's float32 computation.
        desc=desc.to(torch.float16).float().reshape(batch,views,-1)
        return self.head(desc,geometry.float())
