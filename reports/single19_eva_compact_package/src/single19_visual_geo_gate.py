"""One classifier with visual-conditioned geometry use, no prediction ensemble."""
import torch
from torch import nn
from src.frozen_view_head import FrozenViewHead


class VisualGeometryGate(FrozenViewHead):
    def __init__(self, image_dim, geometry_dim, width=256, zero_condition=False):
        super().__init__(image_dim, geometry_dim, width=width)
        self.zero_condition = zero_condition
        # Preserve base initialization and subsequent dropout RNG exactly.
        with torch.random.fork_rng(devices=[]):
            self.visual_geometry_gate = nn.Linear(3 * width, 128)
        nn.init.zeros_(self.visual_geometry_gate.weight)
        nn.init.zeros_(self.visual_geometry_gate.bias)

    def condition_geometry(self, pooled_visual, geometry_encoded):
        condition = torch.zeros_like(pooled_visual) if self.zero_condition else pooled_visual
        return geometry_encoded * (1 + self.visual_geometry_gate(condition).tanh())

    def forward(self, views, geometry):
        encoded = self.project(views)
        geometry_encoded = self.geometry(geometry)
        attention = self.attention(encoded).softmax(dim=1)
        per_class = torch.einsum('bvc,bvd->bcd', attention, encoded)
        local = (per_class * self.class_weight).sum(-1) + self.class_bias
        pooled_visual = torch.cat([encoded.mean(1), encoded.amax(1), encoded.std(1)], 1)
        conditioned = self.condition_geometry(pooled_visual, geometry_encoded)
        return self.global_head(torch.cat([pooled_visual, conditioned], 1)) + local
