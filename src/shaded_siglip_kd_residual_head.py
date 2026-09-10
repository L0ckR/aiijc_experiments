"""Zero-preserving shaded-CLIP residual over the original SigLIP KD student."""
import torch
from torch import nn
from src.frozen_view_head_v2 import FrozenViewHeadV2

class ShadedSiglipKDResidualHead(nn.Module):
    def __init__(self, geometry_dim: int = 766, width: int = 256):
        super().__init__()
        self.base = FrozenViewHeadV2(2304, geometry_dim, targets=11, width=width)
        # Branch initialization must not advance the dropout RNG inherited from base.
        with torch.random.fork_rng(devices=[]):
            self.shaded_project = nn.Sequential(nn.Linear(2048, 256), nn.GELU())
            self.shaded_output = nn.Linear(3 * 256, 11)
            nn.init.zeros_(self.shaded_output.weight); nn.init.zeros_(self.shaded_output.bias)

    def forward(self, views, geometry, shaded, enabled: bool):
        logits = self.base(views, geometry)
        if not enabled:
            return logits
        if shaded.shape != (len(views), 6, 2048):
            raise ValueError('expected [batch,6,2048] shaded CLIP views')
        z = self.shaded_project(shaded)
        pooled = torch.cat((z.mean(1), z.amax(1), z.std(1)), dim=-1)
        return logits + self.shaded_output(pooled)
