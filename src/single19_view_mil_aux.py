"""Train-only, bag-level defect supervision of shared projected view tokens."""
import math
import torch
from torch import nn
from src.frozen_view_head import FrozenViewHead

class ViewMILAux(FrozenViewHead):
    def __init__(self, image_dim=2304, geometry_dim=408):
        super().__init__(image_dim, geometry_dim)
        # Preserve the original head's global RNG progression and parameters.
        with torch.random.fork_rng(devices=[]):
            self.mil_head = nn.Linear(256, 10)

    def forward(self, views, geometry, return_aux=False):
        primary = super().forward(views, geometry)
        if not return_aux:
            return primary
        # project has no dropout/state; this recomputation is exactly the same
        # shared token mapping used by the primary forward, with joined gradients.
        per_view = self.mil_head(self.project(views))
        bag = torch.logsumexp(per_view, dim=1) - math.log(views.shape[1])
        return primary, bag


def mil_loss(bag, defects, positive_weight, defect_weight):
    assert bag.shape == defects.shape and bag.shape[-1] == 10
    element = torch.nn.functional.binary_cross_entropy_with_logits(
        bag, defects, pos_weight=positive_weight, reduction='none')
    return (element * (defect_weight / defect_weight.sum())).sum(1).mean()
