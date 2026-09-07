"""Calibrate quality and defects from explicitly separate probability sources."""
from __future__ import annotations

import numpy as np

from src.metrics import enforce_quality_consistency, optimize_quality_blend, optimize_thresholds


def _validate(quality, defects):
    quality, defects = np.asarray(quality), np.asarray(defects)
    if quality.ndim != 2 or quality.shape[1] != 11 or defects.shape != (len(quality), 10):
        raise ValueError("Expected quality source N×11 and defect source N×10")
    if not np.isfinite(quality).all() or not np.isfinite(defects).all():
        raise ValueError("Probability sources must be finite")
    if np.any(quality < 0) or np.any(quality > 1) or np.any(defects < 0) or np.any(defects > 1):
        raise ValueError("Probability sources must be in [0,1]")
    return quality, defects


def fit_block_calibration(labels, quality_probabilities, defect_probabilities):
    quality, defects = _validate(quality_probabilities, defect_probabilities)
    labels = np.asarray(labels)
    if labels.shape != quality.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary N×11 in source order")
    alpha, rule, thresholds, _ = optimize_quality_blend(labels, quality)
    return {
        "quality_alpha": float(alpha),
        "quality_rule": rule,
        "quality_threshold": float(thresholds[-1]),
        "defect_thresholds": optimize_thresholds(labels[:, :10], defects).tolist(),
    }


def apply_block_calibration(quality_probabilities, defect_probabilities, calibration):
    quality, defects = _validate(quality_probabilities, defect_probabilities)
    adjusted_quality = enforce_quality_consistency(
        quality, calibration["quality_alpha"], calibration["quality_rule"]
    )[:, -1]
    return np.column_stack([
        defects >= np.asarray(calibration["defect_thresholds"]),
        adjusted_quality >= calibration["quality_threshold"],
    ]).astype(np.int8)
