"""Auxiliary ranking objective for binary good-mesh quality."""
import torch
from torch.nn import functional as F


def quality_ranking_loss(logits, targets):
    """Average all good/bad pairs; absent classes contribute differentiable zero."""
    if logits.ndim != 1 or targets.shape != logits.shape:
        raise ValueError('Expected matching one-dimensional quality tensors')
    if not torch.all((targets == 0) | (targets == 1)):
        raise ValueError('Ranking requires binary targets')
    positive = logits[targets == 1]
    negative = logits[targets == 0]
    if not positive.numel() or not negative.numel():
        return logits.sum() * 0
    return F.softplus(negative[:, None] - positive[None, :]).mean()
