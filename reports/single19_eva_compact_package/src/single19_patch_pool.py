"""Opt-in supervised input-projection adaptation with every transformer block frozen."""
from src.dino_stat_net import DinoStatNet


class PatchPoolNet(DinoStatNet):
    def __init__(self,*args,unfreeze_patch_embed=False,**kwargs):
        super().__init__(*args,**kwargs)
        if unfreeze_patch_embed:
            if kwargs.get('backbone')!='vit_so400m_patch16_siglip_384.v2_webli':
                raise ValueError('Patch-pool gate requires SigLIP SO400M')
            if kwargs.get('unfreeze_blocks',4)!=0 or not kwargs.get('unfreeze_pool',False):
                raise ValueError('Patch-pool gate requires zero trainable blocks and trainable pool')
            self.backbone.patch_embed.proj.requires_grad_(True)
