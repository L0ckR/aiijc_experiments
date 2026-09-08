"""Joint global/spatial SigLIP readout for matched frozen and adapted encoders."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from src.single19_dense import pool_spatial_tokens

class SpatialVisualLoRANet(nn.Module):
    def __init__(self, backbone, head, checkpointing=True):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.checkpointing = checkpointing
    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self
    def forward(self, images, geometry):
        batch, views = images.shape[:2]
        flat = images.flatten(0, 1)
        # Inputs follow uint8 resize -> /255 -> .5/.5 normalization.
        pixels = ((flat.float() + 1) * 127.5).round()
        foreground = (pixels < 245).any(1, keepdim=True).float()
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            tokens = self.backbone.patch_embed(flat)
            tokens = self.backbone.norm_pre(self.backbone.patch_drop(self.backbone._pos_embed(tokens)))
            for block in self.backbone.blocks:
                active = any(parameter.requires_grad for parameter in block.parameters())
                if self.training and self.checkpointing and active:
                    tokens = checkpoint(block, tokens, use_reentrant=False)
                else:
                    tokens = block(tokens)
            tokens = self.backbone.norm(tokens)
            pooled = self.backbone.forward_head(tokens, pre_logits=True)
        global_features = torch.cat([pooled.float(), tokens.float().mean(1)], 1)
        dense, occupancy = pool_spatial_tokens(tokens.float(), foreground, grid=8)
        return self.head(global_features.reshape(batch, views, -1), geometry.float(),
                         dense.reshape(batch, views, 64, -1), occupancy.reshape(batch, views, 64))
