"""Numerically exact threshold calibration for future experiments.

This module deliberately does not replace the legacy optimizer in ``src.metrics``;
historical experiment recipes depend on that implementation byte-for-byte.
"""
from __future__ import annotations

import numpy as np


def _validate(labels: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if labels.ndim != 2 or probabilities.ndim != 2 or labels.shape != probabilities.shape:
        raise ValueError("labels and probabilities must have the same two-dimensional shape")
    if labels.shape[0] == 0 or labels.shape[1] == 0:
        raise ValueError("labels and probabilities must be non-empty")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary")
    return labels.astype(np.int8, copy=False), probabilities.astype(np.float64, copy=False)


def _separating_threshold(included_score: float, excluded_score: float | None) -> float:
    """Return t such that included_score >= t > excluded_score when one exists."""
    if excluded_score is None:
        return included_score
    midpoint = excluded_score + (included_score - excluded_score) / 2.0
    # Adjacent float64 values may have no representable number strictly between
    # them. The included score itself still realizes the intended >= decision.
    if not (excluded_score < midpoint <= included_score):
        return included_score
    return midpoint


def optimize_f1_thresholds(labels: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Optimize independent binary F1 thresholds using float64 decision cuts.

    Equal probabilities are kept as an indivisible group. If several cutoffs
    attain the same F1, the first cutoff in descending-score order is selected,
    matching the historical sparse-prediction tie policy. A target with no
    positives receives the smallest float64 threshold strictly above its
    observed maximum, including when that maximum is 1.0.
    """
    labels, probabilities = _validate(labels, probabilities)
    thresholds = np.empty(labels.shape[1], dtype=np.float64)
    for column in range(labels.shape[1]):
        truth = labels[:, column].astype(np.int64, copy=False)
        scores = probabilities[:, column]
        if truth.sum() == 0:
            thresholds[column] = np.nextafter(scores.max(), np.inf)
            continue
        order = np.argsort(-scores, kind="stable")
        sorted_truth = truth[order]
        sorted_scores = scores[order]
        tp = np.cumsum(sorted_truth, dtype=np.int64)
        fp = np.cumsum(1 - sorted_truth, dtype=np.int64)
        positives = int(sorted_truth.sum())
        f1 = 2.0 * tp / np.maximum(2 * tp + fp + positives - tp, 1)
        group_ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
        best = int(group_ends[np.argmax(f1[group_ends])])
        excluded = float(sorted_scores[best + 1]) if best + 1 < len(sorted_scores) else None
        thresholds[column] = _separating_threshold(float(sorted_scores[best]), excluded)
    return thresholds
