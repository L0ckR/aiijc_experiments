"""Frozen six-view head plus a controlled PointNeXt residual block."""
from __future__ import annotations
import torch
from torch import nn
from src.frozen_view_head import FrozenViewHead


def masked_point_moments(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = mask.bool()
    count = mask.sum(1, keepdim=True).clamp_min(1).to(values.dtype)
    masked = values.masked_fill(~mask[..., None], 0)
    mean = masked.sum(1) / count
    variance = ((masked - mean[:, None]).square() * mask[..., None]).sum(1) / count
    maximum = values.masked_fill(~mask[..., None], torch.finfo(values.dtype).min).amax(1)
    maximum = torch.where(mask.any(1, keepdim=True), maximum, torch.zeros_like(maximum))
    return mean, maximum, (variance + 1e-8).sqrt()


class PointNeXtLocalResidualHead(nn.Module):
    """Adds a 512-D PointNeXt residual immediately before the base 512→11 map.

    `residual_enabled=False` leaves the complete FrozenViewHead computation intact
    and returns exactly its logits.  The point branch has no dropout.
    """
    def __init__(self, image_dim: int = 3840, geometry_dim: int = 766, targets: int = 11, width: int = 256):
        super().__init__()
        self.image_dim, self.geometry_dim, self.targets = image_dim, geometry_dim, targets
        self.base = FrozenViewHead(image_dim=image_dim, geometry_dim=geometry_dim, targets=targets, width=width)
        self.local = nn.Linear(1024, 128)
        self.xyz = nn.Linear(3, 128)
        self.native_global = nn.Linear(1024, 128)
        self.residual = nn.Linear(512, 512)
        self.point_activation = nn.GELU()

    def _base_prehit(self, views: torch.Tensor, geometry: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if views.ndim != 3 or views.shape[1:] != (6, self.image_dim) or geometry.shape != (len(views), self.geometry_dim):
            raise ValueError("six-view/global geometry shape")
        encoded = self.base.project(views)
        geometry_encoded = self.base.geometry(geometry)
        attention = self.base.attention(encoded).softmax(dim=1)
        per_class = torch.einsum("bvc,bvd->bcd", attention, encoded)
        local_logits = (per_class * self.base.class_weight).sum(-1) + self.base.class_bias
        pooled = torch.cat([encoded.mean(1), encoded.amax(1), encoded.std(1), geometry_encoded], 1)
        # FrozenViewHead.global_head is LayerNorm, Dropout, Linear, GELU, Dropout, Linear.
        prefix = self.base.global_head[:5](pooled)
        return prefix, local_logits

    def forward(self, views: torch.Tensor, geometry: torch.Tensor, local: torch.Tensor, xyz: torch.Tensor,
                native_global: torch.Tensor, mask: torch.Tensor, residual_enabled: bool = True) -> torch.Tensor:
        prefix, local_logits = self._base_prehit(views, geometry)
        if not residual_enabled:
            return self.base.global_head[5](prefix) + local_logits
        n = len(views)
        if (local.shape != (n, 64, 1024) or xyz.shape != (n, 64, 3)
                or native_global.shape != (n, 1024) or mask.shape != (n, 64)):
            raise ValueError("PointNeXt local/global input shape")
        if not mask.bool().any(1).all():
            raise ValueError("PointNeXt object without valid local tokens")
        tokens = self.point_activation(self.local(local) + self.xyz(xyz))
        mean, maximum, std = masked_point_moments(tokens, mask)
        point = torch.cat([mean, maximum, std, self.point_activation(self.native_global(native_global))], 1)
        # The PointNeXt branch perturbs the shared 512-D representation before
        # the same final FrozenViewHead 512→11 linear map.
        return self.base.global_head[5](prefix + self.point_activation(self.residual(point))) + local_logits
