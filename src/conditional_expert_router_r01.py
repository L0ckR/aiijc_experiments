"""Reusable quality-expert routing primitives without a fresh quality head."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


EXPERT_COUNT = 7
ROUTER_CONTEXT_DIM = 2468


def _float_tensor(value, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if not tensor.dtype.is_floating_point or not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite floating point")
    return tensor


def _expert_tensor(probabilities) -> torch.Tensor:
    value = _float_tensor(probabilities, "expert probabilities")
    if value.ndim != 2 or value.shape[1] != EXPERT_COUNT or (value < 0).any() or (value > 1).any():
        raise ValueError("expert probabilities must have shape N×7 and lie in [0, 1]")
    return value


def _weight_tensor(weights, rows: int) -> torch.Tensor:
    value = _float_tensor(weights, "router weights")
    if value.shape != (rows, EXPERT_COUNT) or (value < 0).any() or not torch.allclose(value.sum(1), torch.ones(rows, dtype=value.dtype, device=value.device), atol=1e-6, rtol=0):
        raise ValueError("router weights must be N×7 nonnegative rows summing to one")
    return value


def binary_quality_labels(labels, rows: int) -> torch.Tensor:
    """Reject non-binary/non-finite labels before converting their dtype."""
    value = torch.as_tensor(labels)
    if value.ndim != 1 or len(value) != rows or not (value.dtype.is_floating_point or value.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool)):
        raise ValueError("quality labels must be a one-dimensional numeric array")
    if value.dtype.is_floating_point and not torch.isfinite(value).all():
        raise ValueError("quality labels must be finite binary values before cast")
    if not torch.logical_or(value == 0, value == 1).all():
        raise ValueError("quality labels must be finite binary values before cast")
    return value.to(torch.float32)


class FeatureStandardizer:
    """One-shot, dev-only standardization state for a fixed router context."""
    def __init__(self, input_dim: int, clip: float = 10.0):
        if not isinstance(input_dim, int) or input_dim < 0 or not math.isfinite(clip) or clip <= 0:
            raise ValueError("invalid standardizer dimensions")
        self.input_dim, self.clip = input_dim, float(clip)
        self.median = self.std = None
        self.fit_rows = None

    @property
    def fitted(self) -> bool:
        return self.median is not None

    def _validate(self, values) -> np.ndarray:
        value = np.asarray(values)
        if value.ndim != 2 or value.shape[1] != self.input_dim or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ValueError("context must be finite N×input_dim floating point")
        return value.astype(np.float32, copy=False)

    def fit(self, dev_context):
        if self.fitted:
            raise RuntimeError("FeatureStandardizer is already fit; use dev-only state once")
        value = self._validate(dev_context)
        if len(value) == 0:
            raise ValueError("cannot fit an empty dev context")
        self.median = np.median(value, axis=0).astype(np.float32)
        self.std = value.std(0, dtype=np.float64).astype(np.float32)
        self.std[self.std < 1e-6] = 1.0
        self.fit_rows = int(len(value))
        return self

    def transform(self, context) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("FeatureStandardizer must fit dev context before transform")
        value = self._validate(context)
        return np.clip((value - self.median) / self.std, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        if not self.fitted:
            raise RuntimeError("unfit standardizer has no state")
        return {"input_dim": self.input_dim, "clip": self.clip, "median": self.median.copy(), "std": self.std.copy(), "fit_rows": self.fit_rows}


class ConditionalExpertRouter(nn.Module):
    """Zero-initialized linear softmax gate; it never predicts a probability."""
    def __init__(self, context_dim: int = ROUTER_CONTEXT_DIM):
        super().__init__()
        if not isinstance(context_dim, int) or context_dim <= 0:
            raise ValueError("router context_dim must be positive")
        self.context_dim = context_dim
        self.linear = nn.Linear(context_dim, EXPERT_COUNT, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def gate_logits(self, context: torch.Tensor) -> torch.Tensor:
        context = _float_tensor(context, "router context")
        if context.ndim != 2 or context.shape[1] != self.context_dim:
            raise ValueError("router context shape")
        return self.linear(context)

    def gate_weights(self, context: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.gate_logits(context), dim=1)

    forward = gate_weights


def soft_probability(weights, expert_probabilities) -> torch.Tensor:
    """Soft mixture of the supplied experts, with gradients blocked into experts."""
    experts = _expert_tensor(expert_probabilities)
    gates = _weight_tensor(weights, len(experts))
    return (gates * experts.detach()).sum(1)


def hard_probability(weights, expert_probabilities, return_indices: bool = False):
    """First-index ``argmax`` gives deterministic ties and selects an existing expert."""
    experts = _expert_tensor(expert_probabilities)
    gates = _weight_tensor(weights, len(experts))
    indices = torch.argmax(gates, dim=1)
    value = experts.detach().gather(1, indices[:, None]).squeeze(1)
    return (value, indices) if return_indices else value


def expected_loss(weights, expert_probabilities, quality_labels) -> torch.Tensor:
    """Mean expected BCE with expert probabilities clipped only for the loss."""
    experts = _expert_tensor(expert_probabilities)
    gates = _weight_tensor(weights, len(experts))
    labels = binary_quality_labels(quality_labels, len(experts)).to(device=experts.device, dtype=experts.dtype)
    loss_experts = experts.detach().clamp(1e-5, 1 - 1e-5)
    per_expert = F.binary_cross_entropy(loss_experts, labels[:, None].expand_as(experts), reduction="none")
    return (gates * per_expert).sum(1).mean()
