"""Spatial summaries of foreground patch distances to independent normal objects."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


VIEW_FEATURES = ["valid_fraction", "distance_mean", "distance_std", "distance_q50",
                 "distance_q90", "distance_q99", "distance_top10_mean",
                 "fraction_above_020", "largest_component_above_020",
                 "fraction_above_035", "largest_component_above_035",
                 "horizontal_variation", "vertical_variation"]
FEATURE_NAMES = ([f"view{v}_{name}" for v in range(6) for name in VIEW_FEATURES]
                 + [f"views_{stat}_{name}" for stat in ("mean", "max", "std")
                    for name in VIEW_FEATURES]
                 + ["reference_cosine_top1", "reference_cosine_top5_mean",
                    "reference_cosine_top5_std", "reference_foreground_patches"])


def summarize_distances(distance: np.ndarray, occupancy: np.ndarray,
                        reference_cosines: np.ndarray, reference_patches: int,
                        foreground_threshold: float = .25) -> np.ndarray:
    """Empty views have explicit occupancy zero and finite zero statistics.

    Background cannot contribute to distance statistics or connected components.
    No threshold, normalization, or category decision is fitted on query labels.
    """
    if distance.shape != occupancy.shape or distance.ndim != 3 or distance.shape[0] != 6:
        raise ValueError("Expected matching six-view distance/occupancy rasters")
    valid = occupancy >= foreground_threshold
    if not np.isfinite(distance[valid]).all():
        raise ValueError("Nonfinite foreground distances")
    rows = []
    for d, mask in zip(distance, valid):
        values = d[mask]
        row = [float(mask.mean())]
        if not len(values):
            rows.append(row + [0.] * (len(VIEW_FEATURES) - 1))
            continue
        q50, q90, q99 = np.quantile(values, [.5, .9, .99])
        row.extend([float(values.mean()), float(values.std()), q50, q90, q99,
                    float(np.sort(values)[-max(1, int(np.ceil(.1 * len(values)))):].mean())])
        for threshold in (.20, .35):
            anomaly = mask & (d > threshold)
            components, count = ndimage.label(anomaly)
            largest = int(np.bincount(components.ravel())[1:].max()) if count else 0
            row.extend([float(anomaly.sum() / len(values)), largest / len(values)])
        for axis in (1, 0):
            neighbor = np.diff(mask.astype(np.int8), axis=axis) == 0
            source = mask[:, :-1] if axis == 1 else mask[:-1]
            pair = neighbor & source
            diff = np.abs(np.diff(d, axis=axis))
            row.append(float(diff[pair].mean()) if pair.any() else 0.)
        rows.append(row)
    a = np.asarray(rows, dtype=np.float32)
    result = np.r_[a.ravel(), a.mean(0), a.max(0), a.std(0),
                   reference_cosines[0], reference_cosines.mean(),
                   reference_cosines.std(), np.log1p(reference_patches)].astype(np.float32)
    if len(result) != len(FEATURE_NAMES) or not np.isfinite(result).all():
        raise ValueError("Invalid spatial summary")
    return result
