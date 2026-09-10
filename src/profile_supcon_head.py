"""Frozen six-view joint classifier with an optional SupCon projection branch."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from src.frozen_view_head import FrozenViewHead

class ProfileSupConHead(nn.Module):
    """Exposes FrozenViewHead's post-dropout 512-D prefix without changing logits."""
    def __init__(self, image_dim: int=3840, geometry_dim: int=766, targets: int=11, width: int=256):
        super().__init__()
        self.base = FrozenViewHead(image_dim=image_dim, geometry_dim=geometry_dim, targets=targets, width=width)
        self.projection = nn.Linear(512, 128)
        self.image_dim, self.geometry_dim, self.targets = image_dim, geometry_dim, targets

    def _prefix_local(self, views: torch.Tensor, geometry: torch.Tensor):
        if views.ndim != 3 or views.shape[1:] != (6, self.image_dim) or geometry.shape != (len(views), self.geometry_dim):
            raise ValueError("expected Bx6ximage_dim views and Bxgeometry_dim geometry")
        encoded = self.base.project(views)
        geo = self.base.geometry(geometry)
        attention = self.base.attention(encoded).softmax(dim=1)
        per_class = torch.einsum("bvc,bvd->bcd", attention, encoded)
        local_logits = (per_class * self.base.class_weight).sum(-1) + self.base.class_bias
        pooled = torch.cat([encoded.mean(1), encoded.amax(1), encoded.std(1), geo], 1)
        # Exactly FrozenViewHead's LayerNorm, dropout, Linear, GELU, dropout prefix.
        return self.base.global_head[:5](pooled), local_logits

    def forward_with_hidden(self, views: torch.Tensor, geometry: torch.Tensor):
        prefix, local_logits = self._prefix_local(views, geometry)
        logits = self.base.global_head[5](prefix) + local_logits
        return logits, F.normalize(self.projection(prefix), dim=-1)

    def forward(self, views: torch.Tensor, geometry: torch.Tensor):
        return self.forward_with_hidden(views, geometry)[0]

def exact_profile_supcon(embeddings: torch.Tensor, profiles: torch.Tensor, temperature: float=.07, base_temperature: float=.07):
    """All-view supervised contrastive loss; each matching profile is positive except self."""
    if embeddings.ndim != 2 or profiles.ndim != 2 or len(embeddings) != len(profiles) or len(embeddings) < 2:
        raise ValueError("embeddings/profiles shapes")
    if temperature <= 0 or base_temperature <= 0:
        raise ValueError("temperatures must be positive")
    z = F.normalize(embeddings, dim=1)
    logits = z @ z.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    profile_equal = (profiles[:, None, :] == profiles[None, :, :]).all(-1)
    positive = profile_equal & ~eye
    if not positive.any(1).all():
        raise ValueError("every anchor needs a non-self positive")
    # Use finite logits for all elements; denominator excludes only the diagonal.
    denom_logits = logits.masked_fill(eye, float("-inf"))
    log_denom = torch.logsumexp(denom_logits, dim=1, keepdim=True)
    log_prob = logits - log_denom
    positive_logprob = torch.where(positive, log_prob, torch.zeros_like(log_prob))
    per_anchor = -positive_logprob.sum(1) / positive.sum(1)
    return (temperature / base_temperature) * per_anchor.mean()
