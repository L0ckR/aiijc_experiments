from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def competition_score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    quality = f1_score(y_true[:, -1], y_pred[:, -1], zero_division=0)
    artefacts = f1_score(y_true[:, :-1], y_pred[:, :-1], average="weighted", zero_division=0)
    return {"quality_f1": quality, "artefacts_f1": artefacts, "score": 10 * (quality + artefacts)}


def optimize_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Optimize separable F1 terms over observed probability breakpoints."""
    thresholds = np.empty(y_true.shape[1], dtype=np.float32)
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() == 0:
            thresholds[j] = 1.0
            continue
        order = np.argsort(-probabilities[:, j], kind="stable")
        truth, scores = y_true[order, j].astype(np.int64), probabilities[order, j]
        tp, fp, positives = np.cumsum(truth), np.cumsum(1 - truth), truth.sum()
        f1 = 2 * tp / np.maximum(2 * tp + fp + positives - tp, 1)
        candidates = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
        best = candidates[np.argmax(f1[candidates])]
        next_score = scores[best + 1] if best + 1 < len(scores) else -1e-6
        thresholds[j] = (scores[best] + next_score) / 2
    return thresholds.clip(0.001, 0.999)


def enforce_quality_consistency(probabilities: np.ndarray, alpha: float, rule: str = "product") -> np.ndarray:
    result = probabilities.copy()
    no_defect = (np.prod(1.0 - result[:, :-1], axis=1) if rule == "product"
                 else 1.0 - result[:, :-1].max(axis=1))
    result[:, -1] = alpha * result[:, -1] + (1.0 - alpha) * no_defect
    return result


def optimize_quality_blend(y_true: np.ndarray, probabilities: np.ndarray):
    best = (-1.0, 1.0, "product", None, None)
    for rule in ("product", "max"):
        for alpha in np.linspace(0, 1, 21):
            blended = enforce_quality_consistency(probabilities, float(alpha), rule)
            thresholds = optimize_thresholds(y_true, blended)
            metrics = competition_score(y_true, blended >= thresholds)
            if metrics["score"] > best[0]: best = (metrics["score"], float(alpha), rule, thresholds, metrics)
    return best[1], best[2], best[3], best[4]
