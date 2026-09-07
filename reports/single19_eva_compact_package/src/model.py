from __future__ import annotations

import timm
import torch
from torch import nn


class MultiViewNet(nn.Module):
    def __init__(self, geometry_dim: int, n_targets: int, backbone: str = "convnext_tiny.fb_in22k_ft_in1k",
                 pretrained: bool = True, dropout: float = .3, stat_dim: int = 0):
        super().__init__()
        self.backbone_name = backbone
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="avg")
        dim = self.backbone.num_features
        self.view_attention = nn.Sequential(nn.Linear(dim, dim // 4), nn.Tanh(), nn.Linear(dim // 4, 1))
        self.geometry_encoder = nn.Sequential(
            nn.LayerNorm(geometry_dim), nn.Linear(geometry_dim, 128), nn.GELU(), nn.Dropout(dropout / 2),
            nn.Linear(128, 128), nn.GELU(),
        )
        self.geometry_dim = geometry_dim
        self.stat_encoder = None
        if stat_dim:
            self.stat_encoder = nn.Sequential(nn.LayerNorm(stat_dim), nn.Linear(stat_dim, 256),
                nn.GELU(), nn.Dropout(dropout / 2), nn.Linear(256, 128))
            # Exact warm-start equivalence to the original checkpoint in eval mode.
            nn.init.zeros_(self.stat_encoder[-1].weight)
            nn.init.zeros_(self.stat_encoder[-1].bias)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 4 + 128), nn.Dropout(dropout), nn.Linear(dim * 4 + 128, 512),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(512, n_targets),
        )

    def forward(self, images: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        batch, views = images.shape[:2]
        flat = images.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        encoded = self.backbone(flat).reshape(batch, views, -1)
        weights = self.view_attention(encoded).softmax(1)
        pooled = torch.cat((encoded.mean(1), encoded.amax(1), encoded.std(1), (encoded * weights).sum(1)), dim=1)
        geom = self.geometry_encoder(geometry[:, :self.geometry_dim])
        if self.stat_encoder is not None:
            geom = geom + self.stat_encoder(geometry[:, self.geometry_dim:])
        return self.head(torch.cat((pooled, geom), dim=1))


# Alias retained for compatibility with old imports.
MeshQualityNet = MultiViewNet
