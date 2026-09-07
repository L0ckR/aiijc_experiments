"""Evaluate the fixed OCR head when only the abstract probability may change."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def main() -> None:
    output = Path("experiments/ensembles/reports/20260907_ocr_abstract_only_ablation_r01")
    output.mkdir(parents=True, exist_ok=True)
    abstract = TARGET_COLUMNS.index("OUTPUT:abstract")
    records = []
    for seed in (42, 43):
        zero = np.load(f"experiments/siglip/reports/20260907_ocr_residual_screen_r01/zero_{seed}.npz")
        ocr = np.load(f"experiments/siglip/reports/20260907_ocr_residual_screen_r01/ocr_{seed}.npz")
        if not np.array_equal(zero["ids"], ocr["ids"]) or not np.array_equal(zero["labels"], ocr["labels"]):
            raise ValueError("arms do not align")
        candidate = zero["probabilities"].copy()
        candidate[:, abstract] = ocr["probabilities"][:, abstract]
        labels = zero["labels"]
        alpha0, rule0, thresholds0, _ = optimize_quality_blend(labels[:500], zero["probabilities"][:500])
        alpha1, rule1, thresholds1, _ = optimize_quality_blend(labels[:500], candidate[:500])
        baseline = enforce_quality_consistency(zero["probabilities"][500:], alpha0, rule0) >= thresholds0
        binary = enforce_quality_consistency(candidate[500:], alpha1, rule1) >= thresholds1
        base_score, candidate_score = competition_score(labels[500:], baseline), competition_score(labels[500:], binary)
        records.append({"seed": seed, "baseline": base_score, "candidate": candidate_score, "delta": candidate_score["score"] - base_score["score"], "abstract_f1_delta": float(f1_score(labels[500:, abstract], binary[:, abstract]) - f1_score(labels[500:, abstract], baseline[:, abstract])), "quality_f1_delta": candidate_score["quality_f1"] - base_score["quality_f1"], "changed_cells": int((baseline != binary).sum()), "calibration": {"baseline": {"alpha": alpha0, "rule": rule0, "thresholds": thresholds0.tolist()}, "candidate": {"alpha": alpha1, "rule": rule1, "thresholds": thresholds1.tolist()}}})
    result = {"records": records, "mean_delta": float(np.mean([x["delta"] for x in records])), "limitations": "Fixed abstract-only ablation of one already-trained OCR residual; calibration is fit only on its 500 rows."}
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
