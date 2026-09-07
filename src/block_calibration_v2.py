"""Versioned, numerically robust separate-block calibration for future runs."""
from __future__ import annotations

import json
import numpy as np

from .calibration_thresholds import optimize_f1_thresholds
from .config import TARGET_COLUMNS
from .metrics import enforce_quality_consistency

SCHEMA = "ai_challenge.block_calibration"
VERSION = 2


def _arrays(labels=None, quality=None, defects=None):
    quality = np.asarray(quality)
    defects = np.asarray(defects)
    if quality.ndim != 2 or quality.shape[1] != 11 or defects.shape != (len(quality), 10) or len(quality) == 0:
        raise ValueError("quality must be N×11 and defects N×10 with N > 0")
    if not np.isfinite(quality).all() or not np.isfinite(defects).all():
        raise ValueError("probabilities must be finite")
    if np.any(quality < 0) or np.any(quality > 1) or np.any(defects < 0) or np.any(defects > 1):
        raise ValueError("probabilities must lie in [0, 1]")
    if labels is None:
        return None, quality.astype(np.float64, copy=False), defects.astype(np.float64, copy=False)
    labels = np.asarray(labels)
    if labels.shape != quality.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary N×11")
    return labels.astype(np.int8, copy=False), quality.astype(np.float64, copy=False), defects.astype(np.float64, copy=False)


def _f1(y, prediction):
    y = np.asarray(y, dtype=bool); prediction = np.asarray(prediction, dtype=bool)
    tp = np.count_nonzero(y & prediction); fp = np.count_nonzero(~y & prediction); fn = np.count_nonzero(y & ~prediction)
    return 0.0 if 2 * tp + fp + fn == 0 else 2.0 * tp / (2 * tp + fp + fn)


def validate_recipe(recipe):
    if not isinstance(recipe, dict) or set(recipe) != {"schema", "version", "target_columns", "quality", "defects"}:
        raise ValueError("invalid calibration recipe schema")
    if recipe["schema"] != SCHEMA or type(recipe["version"]) is not int or recipe["version"] != VERSION or not isinstance(recipe["target_columns"], list) or recipe["target_columns"] != TARGET_COLUMNS:
        raise ValueError("unsupported calibration recipe schema/version/targets")
    quality, defects = recipe["quality"], recipe["defects"]
    if not isinstance(quality, dict) or set(quality) != {"alpha", "rule", "threshold"} or quality["rule"] not in ("product", "max"):
        raise ValueError("invalid quality recipe")
    if not isinstance(defects, dict) or set(defects) != {"thresholds"} or not isinstance(defects["thresholds"], list) or len(defects["thresholds"]) != 10:
        raise ValueError("invalid defect recipe")
    raw_numbers = [quality["alpha"], quality["threshold"], *defects["thresholds"]]
    if any(type(value) not in (int, float) for value in raw_numbers):
        raise ValueError("calibration values must be JSON numbers")
    numbers = np.asarray(raw_numbers, dtype=np.float64)
    if not np.isfinite(numbers).all() or not 0 <= numbers[0] <= 1:
        raise ValueError("invalid calibration values")
    return {"schema": SCHEMA, "version": VERSION, "target_columns": list(TARGET_COLUMNS),
            "quality": {"alpha": float(numbers[0]), "rule": quality["rule"], "threshold": float(numbers[1])},
            "defects": {"thresholds": numbers[2:].tolist()}}


def fit_block_calibration_v2(labels, quality_probabilities, defect_probabilities):
    labels, quality, defects = _arrays(labels, quality_probabilities, defect_probabilities)
    defect_thresholds = optimize_f1_thresholds(labels[:, :10], defects)
    best = None
    for rule in ("product", "max"):
        for alpha in np.linspace(0.0, 1.0, 21):
            adjusted = enforce_quality_consistency(quality, float(alpha), rule)[:, -1]
            threshold = optimize_f1_thresholds(labels[:, -1:], adjusted[:, None])[0]
            candidate = (_f1(labels[:, -1], adjusted >= threshold), float(alpha), rule, float(threshold))
            if best is None or candidate[0] > best[0]:
                best = candidate
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "target_columns": list(TARGET_COLUMNS),
        "quality": {"alpha": best[1], "rule": best[2], "threshold": best[3]},
        "defects": {"thresholds": defect_thresholds.tolist()},
    }


def apply_block_calibration_v2(quality_probabilities, defect_probabilities, recipe):
    recipe = validate_recipe(recipe)
    _, quality, defects = _arrays(None, quality_probabilities, defect_probabilities)
    q = recipe["quality"]
    adjusted = enforce_quality_consistency(quality, q["alpha"], q["rule"])[:, -1]
    return np.column_stack([
        defects >= np.asarray(recipe["defects"]["thresholds"], dtype=np.float64),
        adjusted >= q["threshold"],
    ]).astype(np.int8)


def recipe_to_json(recipe) -> str:
    recipe = validate_recipe(recipe)
    return json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False)


def recipe_from_json(value: str):
    try:
        recipe = json.loads(value)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("invalid calibration recipe JSON") from error
    return validate_recipe(recipe)
