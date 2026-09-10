"""Fixed 48 scalar summaries; no task labels or learned preprocessing."""
from __future__ import annotations

import numpy as np


PER_VIEW_NAMES = (
    "first_coverage", "first_depth_q25", "first_depth_q50", "first_depth_q75",
    "second_fraction_of_first", "gap_q25", "gap_q50", "gap_q75",
)
FEATURE_NAMES = tuple(f"v{v}_{name}" for v in range(6) for name in PER_VIEW_NAMES)
SECOND_INDICES = np.array([8 * v + j for v in range(6) for j in range(4, 8)], dtype=np.int64)


def summarize_view(first, second, mask1, mask2, epsilon=1e-5):
    first, second = np.asarray(first), np.asarray(second)
    mask1, mask2 = np.asarray(mask1), np.asarray(mask2)
    if (first.ndim != 2 or first.size == 0 or first.shape != second.shape
        or mask1.shape != first.shape or mask2.shape != first.shape
        or mask1.dtype != bool or mask2.dtype != bool
        or not np.isfinite(first).all() or not np.isfinite(second).all()
        or np.any(mask2 & ~mask1) or not np.isfinite(epsilon) or epsilon <= 0):
        raise ValueError("Invalid depth/mask arrays")
    gap = first[mask2] - second[mask2]
    if not (gap > epsilon).all():
        raise ValueError("Second depth must be distinctly behind first")
    result = np.zeros(8, dtype=np.float64)
    n1, n2 = int(mask1.sum()), int(mask2.sum())
    result[0] = n1 / mask1.size
    if n1:
        result[1:4] = np.quantile(first[mask1], [.25, .5, .75])
        result[4] = n2 / n1
    if n2:
        result[5:8] = np.quantile(gap, [.25, .5, .75])
    return result
