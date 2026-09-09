"""A joint classifier for whole-object views and observable mesh components.

The caller supplies the same geometry, metadata and masks for both experimental
arms. Only the component visual tokens differ: repeated whole-object descriptors
versus descriptors of individually framed components. Metadata remains available
even when a real component has no visible render.
"""
from __future__ import annotations

import torch
from torch import nn


def masked_moments(values, valid):
    valid = valid.bool()
    masked = values.masked_fill(~valid[..., None], 0)
    count = valid.sum(1, keepdim=True).clamp_min(1).to(values.dtype)
    mean = masked.sum(1) / count
    variance = ((masked - mean[:, None]).square() * valid[..., None]).sum(1) / count
    maximum = values.masked_fill(~valid[..., None], torch.finfo(values.dtype).min).amax(1)
    maximum = torch.where(valid.any(1, keepdim=True), maximum, torch.zeros_like(maximum))
    return mean, maximum, (variance + 1e-8).sqrt()


class ComponentContextHead(nn.Module):
    def __init__(self, image_dim=1536, geometry_dim=766, relation_dim=15, width=128, targets=11):
        super().__init__()
        self.image_dim, self.geometry_dim, self.relation_dim = image_dim, geometry_dim, relation_dim
        self.visual = nn.Sequential(nn.LayerNorm(image_dim), nn.Linear(image_dim, width), nn.GELU())
        self.relation = nn.Sequential(nn.Linear(relation_dim, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.relation_visual = nn.Linear(64, width)
        self.view_position = nn.Parameter(torch.zeros(1, 6, width))
        self.role = nn.Parameter(torch.zeros(2, width))
        self.context = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=.1, activation='gelu', batch_first=True),
            num_layers=1, enable_nested_tensor=False)
        self.geometry = nn.Sequential(nn.LayerNorm(geometry_dim), nn.Linear(geometry_dim, 128), nn.GELU())
        self.attention = nn.Linear(width, targets)
        self.class_weight = nn.Parameter(torch.randn(targets, width) * .02)
        self.class_bias = nn.Parameter(torch.zeros(targets))
        self.global_head = nn.Sequential(
            nn.LayerNorm(3 * width + 128 + 128), nn.Dropout(.35),
            nn.Linear(3 * width + 128 + 128, 512), nn.GELU(), nn.Dropout(.35), nn.Linear(512, targets))

    def forward(self, organizer_views, component_tokens, geometry, relation, slot_valid, visual_valid):
        n = organizer_views.shape[0]
        if (organizer_views.shape != (n, 6, self.image_dim)
                or component_tokens.shape != (n, 9, self.image_dim)
                or geometry.shape != (n, self.geometry_dim)
                or relation.shape != (n, 9, self.relation_dim)
                or slot_valid.shape != (n, 9) or visual_valid.shape != (n, 9)):
            raise ValueError('Wrong component classifier input shape')
        slot_valid, visual_valid = slot_valid.bool(), visual_valid.bool()
        if (visual_valid & ~slot_valid).any():
            raise ValueError('A visible component must also be a real geometry slot')
        component_tokens = component_tokens.masked_fill(~visual_valid[..., None], 0)
        relation = relation.masked_fill(~slot_valid[..., None], 0)
        rel = self.relation(relation).masked_fill(~slot_valid[..., None], 0)
        global_tokens = self.visual(organizer_views) + self.view_position + self.role[0]
        parts = self.visual(component_tokens) + self.relation_visual(rel) + self.role[1]
        visual_mask = torch.cat([torch.ones((n, 6), dtype=torch.bool, device=visual_valid.device), visual_valid], 1)
        tokens = torch.cat([global_tokens, parts], 1).masked_fill(~visual_mask[..., None], 0)
        tokens = self.context(tokens, src_key_padding_mask=~visual_mask)
        attention = self.attention(tokens).masked_fill(~visual_mask[..., None], -torch.inf).softmax(1)
        per_label = torch.einsum('bnt,bnw->btw', attention, tokens)
        local_logits = (per_label * self.class_weight[None]).sum(-1) + self.class_bias
        mean, maximum, std = masked_moments(tokens, visual_mask)
        rel_mean, rel_max, _ = masked_moments(rel, slot_valid)
        joined = torch.cat([mean, maximum, std, self.geometry(geometry), rel_mean, rel_max], 1)
        return local_logits + self.global_head(joined)
