"""Low-rank visual attention adaptation with frozen pretrained parameters."""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

class VisualLoRA(nn.Module):
    def __init__(self,base,rank=4,alpha=8):
        super().__init__();self.base=base;self.base.requires_grad_(False);self.scale=alpha/rank;self.enabled=True
        self.a=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32));self.b=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32));nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
    def forward(self,x):
        out=self.base(x)
        if self.enabled:
            # Keep adapter matmuls FP32 even while the frozen transformer uses BF16.
            with torch.autocast(device_type=x.device.type,enabled=False):delta=nn.functional.linear(nn.functional.linear(x.float(),self.a),self.b)*self.scale
            out=out+delta.to(out.dtype)
        return out

def install_visual_lora(backbone,rank=4,alpha=8):
    backbone.requires_grad_(False);adapters=[]
    for block in backbone.blocks:
        for name in ['qkv','proj']:
            layer=VisualLoRA(getattr(block.attn,name),rank,alpha);setattr(block.attn,name,layer);adapters.append(layer)
    return adapters

def reset_visual_lora(backbone,scope,seed):
    if scope not in ['last4','all','off']:raise ValueError('Unknown adaptation scope')
    torch.manual_seed(seed)
    for index,block in enumerate(backbone.blocks):
        enabled=scope=='all' or (scope=='last4' and index>=len(backbone.blocks)-4)
        for name in ['qkv','proj']:
            a=getattr(block.attn,name);nn.init.kaiming_uniform_(a.a,a=math.sqrt(5));nn.init.zeros_(a.b);a.enabled=enabled;a.a.requires_grad_(enabled);a.b.requires_grad_(enabled)

class VisualLoRANet(nn.Module):
    def __init__(self,backbone,head,checkpointing=True):super().__init__();self.backbone=backbone;self.head=head;self.checkpointing=checkpointing
    def train(self,mode=True):
        super().train(mode);self.backbone.eval();return self
    def forward(self,images,geometry):
        b,v=images.shape[:2]
        with torch.autocast(device_type=images.device.type,dtype=torch.bfloat16,enabled=images.is_cuda):
            x=self.backbone.patch_embed(images.flatten(0,1));x=self.backbone.norm_pre(self.backbone.patch_drop(self.backbone._pos_embed(x)))
            for block in self.backbone.blocks:
                active=any(p.requires_grad for p in block.parameters())
                x=checkpoint(block,x,use_reentrant=False) if self.training and self.checkpointing and active else block(x)
            x=self.backbone.norm(x);pooled=self.backbone.forward_head(x,pre_logits=True);desc=torch.cat([pooled,x.mean(1)],1)
        return self.head(desc.half().float().reshape(b,v,-1),geometry.float())
