"""Train-only redistribution of quality-negative loss, preserving its total mass."""
import math
import torch
from src.config import TARGET_COLUMNS

HARD_COLUMNS=tuple(TARGET_COLUMNS.index('OUTPUT:'+name) for name in ('simple','lowpoly','noisy'))


def quality_strata_weights(train_targets,factor=1.):
    """Return one loss weight per TRAIN row; no evaluation data is accepted/needed.

    Quality positives stay at one. Among quality negatives, any of the three
    declared defects gets relative factor, then all negative weights are
    divided by the mean raw weight over the entire training-negative population.
    Thus sum negative weights=Nnegative, independent of mini-batch composition.
    """
    if not math.isfinite(factor) or factor<=0:raise ValueError('Factor must be finite and positive')
    if train_targets.ndim!=2 or train_targets.shape[1]!=len(TARGET_COLUMNS) or not len(train_targets):raise ValueError('Expected nonempty training N x 11 labels')
    if not torch.all((train_targets==0)|(train_targets==1)):raise ValueError('Binary train targets required')
    negative=train_targets[:,-1]==0
    hard=(train_targets[:,HARD_COLUMNS]>0).any(1)&negative
    raw=torch.ones(len(train_targets),device=train_targets.device,dtype=torch.float32)
    raw[hard]=factor
    normalizer=raw[negative].mean() if negative.any() else raw.new_tensor(1.)
    weights=torch.where(negative,raw/normalizer,torch.ones_like(raw))
    return weights,{'factor':float(factor),'train_rows':len(train_targets),'negative_rows':int(negative.sum()),
        'hard_negative_rows':int(hard.sum()),'negative_raw_mean':float(normalizer),'negative_weight_sum':float(weights[negative].sum()),
        'positive_weight_sum':float(weights[~negative].sum()),'hard_columns':list(HARD_COLUMNS)}


def apply_quality_weights(elementwise_loss,quality_weights):
    if elementwise_loss.ndim!=2 or elementwise_loss.shape[1]!=11 or quality_weights.shape!=(len(elementwise_loss),):raise ValueError('Expected Nx11 loss and N quality weights')
    factors=torch.ones_like(elementwise_loss)
    factors[:,-1]=quality_weights.to(factors)
    return elementwise_loss*factors
