"""Legacy-call compatible access to exact v2 block calibration.

This module is deliberately additive.  Historical callers of
``src.metrics.optimize_quality_blend`` expect ``(alpha, rule, thresholds,
metrics)`` and serialize the returned 11 thresholds under target names.  The
legacy optimizer clips cuts to ``[.001, .999]`` and couples quality calibration
to its defect tensor.  New callers can import the functions here without
changing that return/JSON shape while using the separately applied v2 blocks.
"""
from __future__ import annotations

import numpy as np

from .block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from .config import TARGET_COLUMNS
from .metrics import competition_score


def _legacy_fields_to_recipe(alpha: float, rule: str, thresholds) -> dict:
    """Convert the historical 11-cut representation into a strict v2 recipe."""
    cuts = np.asarray(thresholds, dtype=np.float64)
    if cuts.shape != (len(TARGET_COLUMNS),):
        raise ValueError(f"thresholds must have shape ({len(TARGET_COLUMNS)},)")
    if not np.isfinite(cuts).all():
        raise ValueError("thresholds must be finite")
    return {
        "schema": "ai_challenge.block_calibration",
        "version": 2,
        "target_columns": list(TARGET_COLUMNS),
        "quality": {"alpha": float(alpha), "rule": rule, "threshold": float(cuts[-1])},
        "defects": {"thresholds": cuts[:10].tolist()},
    }


def optimize_quality_blend_exact(labels, probabilities):
    """Fit exact, separate-block calibration in the legacy optimizer return shape.

    ``thresholds`` is a float64 vector ordered as ``TARGET_COLUMNS``.  It can
    therefore be serialized by existing CLIs with
    ``dict(zip(TARGET_COLUMNS, thresholds.tolist()))``.  The quality source is
    the complete N×11 probability tensor; the defect source is its first ten
    columns, matching the historical single-tensor call contract.
    """
    probabilities = np.asarray(probabilities)
    recipe = fit_block_calibration_v2(labels, probabilities, probabilities[:, :10])
    thresholds = np.asarray(
        [*recipe["defects"]["thresholds"], recipe["quality"]["threshold"]], dtype=np.float64
    )
    binary = apply_block_calibration_v2(probabilities, probabilities[:, :10], recipe)
    metrics = competition_score(np.asarray(labels), binary)
    return recipe["quality"]["alpha"], recipe["quality"]["rule"], thresholds, metrics


def apply_quality_blend_exact(probabilities, alpha: float, rule: str, thresholds):
    """Apply an old-shape calibration tuple through v2's exact apply path."""
    probabilities = np.asarray(probabilities)
    recipe = _legacy_fields_to_recipe(alpha, rule, thresholds)
    return apply_block_calibration_v2(probabilities, probabilities[:, :10], recipe)


def thresholds_to_legacy_json(thresholds) -> dict[str, float]:
    """Return the existing ``calibration.json`` target-name threshold mapping."""
    cuts = np.asarray(thresholds, dtype=np.float64)
    if cuts.shape != (len(TARGET_COLUMNS),) or not np.isfinite(cuts).all():
        raise ValueError(f"thresholds must be {len(TARGET_COLUMNS)} finite values")
    return dict(zip(TARGET_COLUMNS, cuts.tolist()))
