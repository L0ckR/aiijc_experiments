"""Joint semantic-global and component-token classifier for a fixed ablation."""
from __future__ import annotations

import torch
from torch import nn

from src.component_context_head import masked_moments


class ComponentSemanticGlobalHead(nn.Module):
    """Separate projections keep global 3840-D and part 1536-D modalities distinct."""
    def __init__(self, global_dim=3840, part_dim=1536, geometry_dim=766, relation_dim=15, width=128, targets=11):
        super().__init__()
        self.global_dim, self.part_dim, self.geometry_dim, self.relation_dim = global_dim, part_dim, geometry_dim, relation_dim
        self.global_visual = nn.Sequential(nn.LayerNorm(global_dim), nn.Linear(global_dim, width), nn.GELU())
        self.part_visual = nn.Sequential(nn.LayerNorm(part_dim), nn.Linear(part_dim, width), nn.GELU())
        self.relation = nn.Sequential(nn.Linear(relation_dim, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.relation_visual = nn.Linear(64, width)
        self.view_position = nn.Parameter(torch.zeros(1, 6, width))
        self.role = nn.Parameter(torch.zeros(2, width))
        self.context = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=.1, activation="gelu", batch_first=True), num_layers=1, enable_nested_tensor=False)
        self.geometry = nn.Sequential(nn.LayerNorm(geometry_dim), nn.Linear(geometry_dim, 128), nn.GELU())
        self.attention = nn.Linear(width, targets)
        self.class_weight = nn.Parameter(torch.randn(targets, width) * .02)
        self.class_bias = nn.Parameter(torch.zeros(targets))
        self.global_head = nn.Sequential(nn.LayerNorm(3 * width + 128 + 128), nn.Dropout(.35), nn.Linear(3 * width + 128 + 128, 512), nn.GELU(), nn.Dropout(.35), nn.Linear(512, targets))

    def forward(self, global_views, part_tokens, geometry, relation, slot_valid, visual_valid):
        n = global_views.shape[0]
        if (global_views.shape != (n, 6, self.global_dim) or part_tokens.shape != (n, 9, self.part_dim)
                or geometry.shape != (n, self.geometry_dim) or relation.shape != (n, 9, self.relation_dim)
                or slot_valid.shape != (n, 9) or visual_valid.shape != (n, 9)):
            raise ValueError("wrong semantic-global component input shape")
        slot_valid, visual_valid = slot_valid.bool(), visual_valid.bool()
        if (visual_valid & ~slot_valid).any():
            raise ValueError("visible component without geometry slot")
        part_tokens = part_tokens.masked_fill(~visual_valid[..., None], 0)
        relation = relation.masked_fill(~slot_valid[..., None], 0)
        rel = self.relation(relation).masked_fill(~slot_valid[..., None], 0)
        global_tokens = self.global_visual(global_views) + self.view_position + self.role[0]
        parts = self.part_visual(part_tokens) + self.relation_visual(rel) + self.role[1]
        visual_mask = torch.cat([torch.ones((n, 6), dtype=torch.bool, device=visual_valid.device), visual_valid], 1)
        tokens = torch.cat([global_tokens, parts], 1).masked_fill(~visual_mask[..., None], 0)
        tokens = self.context(tokens, src_key_padding_mask=~visual_mask)
        attention = self.attention(tokens).masked_fill(~visual_mask[..., None], -torch.inf).softmax(1)
        per_label = torch.einsum("bnt,bnw->btw", attention, tokens)
        local = (per_label * self.class_weight[None]).sum(-1) + self.class_bias
        mean, maximum, std = masked_moments(tokens, visual_mask)
        rel_mean, rel_max, _ = masked_moments(rel, slot_valid)
        joined = torch.cat([mean, maximum, std, self.geometry(geometry), rel_mean, rel_max], 1)
        return local + self.global_head(joined)
