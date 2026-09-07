"""Direct per-cell logit top-k MIL residual over the fixed dense SigLIP cache."""
from __future__ import annotations

import torch
from torch import nn

from src.frozen_view_head import FrozenViewHead


class DenseTopKLogitHead(nn.Module):
    """Global frozen-view head plus a zero-initialized top-k spatial residual."""

    def __init__(self, image_dim: int, geometry_dim: int, dense_dim: int, labels: int = 11, top_k: int = 8):
        super().__init__()
        self.global_head = FrozenViewHead(image_dim, geometry_dim)
        self.labels, self.top_k = labels, top_k
        self.norm = nn.LayerNorm(dense_dim)
        # Dense features, x/y cell coordinates, view identity and foreground occupancy.
        self.cell = nn.Linear(dense_dim + 4, labels)
        self.residual_bias = nn.Parameter(torch.zeros(labels))
        nn.init.zeros_(self.cell.weight)
        nn.init.zeros_(self.cell.bias)
        coordinates = torch.linspace(-1, 1, 8)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer("xy", torch.stack((xx, yy), -1).reshape(1, 1, 64, 2))
        self.register_buffer("view", torch.linspace(-1, 1, 6).reshape(1, 6, 1, 1))

    def forward(self, views: torch.Tensor, geometry: torch.Tensor, dense: torch.Tensor,
                occupancy: torch.Tensor, zero_spatial: bool = False) -> torch.Tensor:
        if dense.ndim != 4 or dense.shape[1:3] != (6, 64) or occupancy.shape != dense.shape[:3]:
            raise ValueError("Expected B,6,64,D dense features and matching occupancy")
        if zero_spatial:
            dense, occupancy = torch.zeros_like(dense), torch.zeros_like(occupancy)
        batch = dense.shape[0]
        xy = self.xy.expand(batch, 6, 64, 2)
        view = self.view.expand(batch, 6, 64, 1)
        extras = torch.cat((xy, view, occupancy.unsqueeze(-1)), dim=-1)
        logits = self.cell(torch.cat((self.norm(dense), extras), dim=-1)).reshape(batch, 384, self.labels)
        valid = occupancy.reshape(batch, 384) > 0
        masked = logits.masked_fill(~valid.unsqueeze(-1), float("-inf"))
        values = masked.topk(self.top_k, dim=1).values
        values = torch.where(torch.isfinite(values), values, torch.zeros_like(values))
        denominator = valid.sum(1).clamp(max=self.top_k).clamp_min(1).unsqueeze(-1)
        local = values.sum(1) / denominator + self.residual_bias
        return self.global_head(views, geometry) + local
