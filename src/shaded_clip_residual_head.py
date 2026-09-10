"""Add a shaded-CLIP logit residual without altering the audited base path."""
import torch
from torch import nn

from src.pointnext_local_residual_head import PointNeXtLocalResidualHead


class ShadedClipResidualHead(nn.Module):
    def __init__(self):
        super().__init__()
        # Keep the exact initialization and RNG position of the historical zero
        # PointNeXt arm. Its point layers are unused in both current arms.
        self.baseline = PointNeXtLocalResidualHead()
        with torch.random.fork_rng(devices=[]):
            self.shaded_project = nn.Sequential(
                nn.LayerNorm(2048), nn.Linear(2048, 256), nn.GELU())
            self.shaded_output = nn.Linear(3 * 256, 11)
            nn.init.zeros_(self.shaded_output.weight)
            nn.init.zeros_(self.shaded_output.bias)

    def forward(self, views, geometry, shaded, enabled=True):
        logits = self.baseline(views, geometry, None, None, None, None, False)
        if not enabled:
            return logits
        if shaded.shape != (len(views), 6, 2048):
            raise ValueError("Expected six shaded CLIP views with 2048 channels")
        encoded = self.shaded_project(shaded)
        pooled = torch.cat(
            [encoded.mean(1), encoded.amax(1), encoded.std(1)], dim=-1)
        return logits + self.shaded_output(pooled)
