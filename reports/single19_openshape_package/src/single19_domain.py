"""Bounded normal-domain adaptation; reconstruction is not a clean-quality target."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

BACKBONE='vit_base_patch14_dinov2.lvd142m'
REVISION='4685c99dabffe5affac90bd99dbffd25801ae58d'


def patchify(images,patch_size):
    if images.ndim!=4 or patch_size<1 or images.shape[-2]%patch_size or images.shape[-1]%patch_size:
        raise ValueError('Expected BCHW images divisible by positive patch size')
    b,c,h,w=images.shape;p=patch_size
    return images.reshape(b,c,h//p,p,w//p,p).permute(0,2,4,3,5,1).reshape(b,(h//p)*(w//p),p*p,c)


def replace_masked_embeddings(embeddings,mask,mask_token):
    if embeddings.ndim!=3 or mask.shape!=embeddings.shape[:2] or mask.dtype!=torch.bool:
        raise ValueError('Expected BND embeddings and BN boolean mask')
    return torch.where(mask.unsqueeze(-1),mask_token.to(embeddings.dtype).expand_as(embeddings),embeddings)


def sample_patch_mask(occupancy,ratio=.5,generator=None):
    """Mask a fixed fraction within foreground/background strata, train-only RNG."""
    if occupancy.ndim!=2 or not math.isfinite(ratio) or not 0<ratio<1:raise ValueError('Invalid patch mask inputs')
    if not torch.isfinite(occupancy).all() or (occupancy<0).any() or (occupancy>1).any():raise ValueError('Invalid occupancy')
    values=occupancy.detach().cpu();mask=torch.zeros_like(values,dtype=torch.bool)
    for i,row in enumerate(values):
        for foreground in [True,False]:
            indices=torch.nonzero((row>.05)==foreground,as_tuple=False).flatten()
            if len(indices):
                count=max(1,math.ceil(len(indices)*ratio));chosen=indices[torch.randperm(len(indices),generator=generator)[:count]]
                mask[i,chosen]=True
    return mask.to(occupancy.device)


def reconstruction_loss(prediction,rgb,foreground,patch_mask,patch_size,mask_weight=.1):
    """Angular error only on masked foreground interiors; mask BCE on masked pixels."""
    target=patchify(rgb*2-1,patch_size);mass=patchify(foreground,patch_size)[...,0]
    if prediction.shape!=(*target.shape[:-1],4) or patch_mask.shape!=target.shape[:2]:raise ValueError('Prediction/mask shape mismatch')
    norm=target.norm(dim=-1);valid=(mass>=.95)&(norm>1e-6)&patch_mask.unsqueeze(-1)
    direction=F.normalize(prediction[...,:3],dim=-1,eps=1e-6);truth=F.normalize(target,dim=-1,eps=1e-6)
    angular=(1-(direction*truth).sum(-1).clamp(-1,1))
    angular=(angular*valid).sum()/valid.sum().clamp_min(1)
    selected=patch_mask.unsqueeze(-1).expand_as(mass)
    bce=F.binary_cross_entropy_with_logits(prediction[...,3],mass,reduction='none')
    bce=(bce*selected).sum()/selected.sum().clamp_min(1)
    return angular+mask_weight*bce,{'angular':angular,'mask_bce':bce,'masked_foreground_pixels':valid.sum()}


def configure_early_adaptation(backbone,early_blocks):
    if not 1<=early_blocks<len(backbone.blocks):raise ValueError('Invalid early block count')
    backbone.requires_grad_(False);backbone.patch_embed.requires_grad_(True)
    for block in backbone.blocks[:early_blocks]:block.requires_grad_(True)


class DomainLearner(nn.Module):
    def __init__(self,backbone,early_blocks=2,patch_size=14,checkpointing=True,variant='masked'):
        super().__init__()
        if variant not in ['masked','supervised']:raise ValueError('Unknown objective')
        self.backbone=backbone;self.patch_size=patch_size;self.checkpointing=checkpointing;self.variant=variant
        configure_early_adaptation(backbone,early_blocks);width=backbone.num_features
        if variant=='masked':
            self.mask_token=nn.Parameter(torch.zeros(1,1,width))
            self.decoder=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,256),nn.GELU(),nn.Linear(256,patch_size*patch_size*4))
        else:self.classifier=nn.Sequential(nn.LayerNorm(width*2),nn.Linear(width*2,11))

    def train(self,mode=True):
        super().train(mode);self.backbone.eval() # Deterministic pretrained dropout behaviour, gradients remain enabled.
        return self

    def encoder_input(self,images,patch_mask=None):
        x=self.backbone.patch_embed(images)
        if patch_mask is not None:x=replace_masked_embeddings(x,patch_mask,self.mask_token)
        return self.backbone.norm_pre(self.backbone.patch_drop(self.backbone._pos_embed(x)))

    def forward(self,images,patch_mask=None):
        if self.variant=='masked' and patch_mask is None:raise ValueError('Masked objective requires an input mask')
        x=self.encoder_input(images,patch_mask)
        # No no_grad/detach around later frozen blocks: early layers require this path.
        for block in self.backbone.blocks:
            x=checkpoint(block,x,use_reentrant=False) if self.checkpointing and self.training else block(x)
        x=self.backbone.norm(x);prefix=self.backbone.num_prefix_tokens
        if self.variant=='masked':
            return self.decoder(x[:,prefix:]).reshape(len(x),x.shape[1]-prefix,self.patch_size*self.patch_size,4)
        if prefix<1:raise ValueError('Supervised DINO control expects a CLS token')
        return self.classifier(torch.cat([x[:,0],x[:,prefix:].mean(1)],-1))
