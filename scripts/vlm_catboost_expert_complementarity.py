"""Evaluate the predeclared CatBoost defect expert against frozen SigLIP.

This is a fixed diagnostic on the development screen.  It never blends or
re-thresholds quality: the saved SigLIP quality binary is copied exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "4")

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_thresholds


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline(path: Path, rows: int) -> tuple[np.ndarray, np.ndarray, float, str]:
    data = np.load(path, allow_pickle=False)
    if set(data.files) != {"probabilities", "thresholds", "alpha", "rule"}:
        raise ValueError("Unexpected frozen SigLIP baseline schema")
    p = data["probabilities"].astype(np.float64)
    thresholds = data["thresholds"].astype(np.float64)
    alpha, rule = float(data["alpha"]), str(data["rule"])
    if p.shape != (rows, 11) or thresholds.shape != (11,) or rule not in ("product", "max"):
        raise ValueError("Invalid frozen SigLIP baseline dimensions")
    return p, thresholds, alpha, rule


def candidate(path: Path, seed: int, expected_ids: np.ndarray) -> np.ndarray:
    data = np.load(path, allow_pickle=False)
    key = f"qwen4608_plus_geometry_seed{seed}"
    if key not in data.files or "calibration_ids" not in data.files or "screen_ids" not in data.files:
        raise ValueError("CatBoost primary predictions lack required candidate key or IDs")
    ids = np.r_[data["calibration_ids"].astype(str), data["screen_ids"].astype(str)]
    p = data[key].astype(np.float64)
    if not np.array_equal(ids, expected_ids) or p.shape != (len(expected_ids), 11):
        raise ValueError("CatBoost candidate IDs or probability dimensions differ from fixed split")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("CatBoost candidate probabilities outside [0,1]")
    return p


def per_label(y: np.ndarray, base: np.ndarray, mixed: np.ndarray) -> list[dict]:
    support = y.sum(axis=0)
    weights = np.r_[10 * support[:-1] / support[:-1].sum(), 10.0]
    return [{"target": target, "support": int(support[j]), "weight": float(weights[j]),
             "baseline_f1": float(f1_score(y[:, j], base[:, j], zero_division=0)),
             "candidate_f1": float(f1_score(y[:, j], mixed[:, j], zero_division=0)),
             "f1_delta": float(f1_score(y[:, j], mixed[:, j], zero_division=0) - f1_score(y[:, j], base[:, j], zero_division=0)),
             "score_contribution": float(weights[j] * (f1_score(y[:, j], mixed[:, j], zero_division=0) - f1_score(y[:, j], base[:, j], zero_division=0)))}
            for j, target in enumerate(TARGET_COLUMNS)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config
    cfg = json.loads(config_path.read_text())
    out = Path(cfg["output"])
    if (out / "results.json").exists():
        raise FileExistsError("Refusing to overwrite a completed result")
    manifest_path = Path(cfg["manifest"])
    manifest = json.loads(manifest_path.read_text())
    parts = manifest["parts"]
    ids = np.asarray(sum((parts[name]["ids"] for name in ("train", "calibration", "screen")), []), dtype=str)
    if len(ids) != 3074 or len(set(ids)) != 3074 or [len(parts[k]["ids"]) for k in ("train", "calibration", "screen")] != [1553, 500, 1021]:
        raise ValueError("Expected the fixed 1553/500/1021 split")
    labels_path = Path(cfg["labels"])
    y = pd.read_csv(labels_path, dtype={"item_id": str}).set_index("item_id").loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    cal, screen = slice(1553, 2053), slice(2053, None)
    arms = {"semantic_four": [0, 6, 8, 9], "all_defects": list(range(10))}
    if cfg["arms"]["semantic_four"]["targets"] != ["OUTPUT:abstract", "OUTPUT:partial", "OUTPUT:set", "OUTPUT:simple"] or cfg["arms"]["all_defects"]["targets"] != TARGET_COLUMNS[:-1]:
        raise ValueError("Predeclared target groups changed")
    records = []
    sources = {"manifest": sha256(manifest_path), "labels": sha256(labels_path), "config": sha256(config_path), "script": sha256(Path(__file__)), "catboost_primary_predictions": sha256(Path(cfg["candidate_predictions"]))}
    for seed in cfg["seeds"]:
        base_path = Path(cfg["baseline"][str(seed)])
        p_base, baseline_thresholds, alpha, rule = baseline(base_path, len(ids))
        p_candidate = candidate(Path(cfg["candidate_predictions"]), int(seed), ids[1553:])
        binary_base = (enforce_quality_consistency(p_base, alpha, rule) >= baseline_thresholds).astype(np.int8)
        baseline_metrics = competition_score(y[screen], binary_base[screen])
        sources[f"baseline_{seed}"] = sha256(base_path)
        for arm, indices in arms.items():
            p_mixed = 0.9 * p_base[1553:] + 0.1 * p_candidate
            thresholds = optimize_thresholds(y[cal, indices], p_mixed[:500, indices])
            binary = binary_base.copy()
            binary[screen, indices] = (p_mixed[500:, indices] >= thresholds).astype(np.int8)
            if not np.array_equal(binary[:, 10], binary_base[:, 10]):
                raise RuntimeError("Quality binary changed despite fixed-quality protocol")
            metrics = competition_score(y[screen], binary[screen])
            rng = np.random.default_rng(20260907 + int(seed))
            bootstrap = []
            for _ in range(500):
                drawn = rng.integers(0, 1021, 1021)
                bootstrap.append(competition_score(y[screen][drawn], binary[screen][drawn])["score"] - competition_score(y[screen][drawn], binary_base[screen][drawn])["score"])
            records.append({"seed": int(seed), "arm": arm, "targets": [TARGET_COLUMNS[j] for j in indices],
                            "weight": {"baseline": 0.9, "catboost": 0.1},
                            "baseline_calibration_replayed": {"alpha": alpha, "rule": rule, "thresholds": baseline_thresholds.tolist()},
                            "candidate_changed_thresholds": dict(zip((TARGET_COLUMNS[j] for j in indices), thresholds.tolist())),
                            "baseline_metrics_replay": baseline_metrics, "metrics": metrics,
                            "delta": float(metrics["score"] - baseline_metrics["score"]),
                            "conditional_bootstrap95": np.quantile(bootstrap, [.025, .975]).tolist(),
                            "quality_binary_exact": True, "quality_binary_changed": 0,
                            "per_label": per_label(y[screen], binary_base[screen], binary[screen])})
    result = {"status": "completed", "rows": {"train": 1553, "calibration": 500, "screen": 1021},
              "target_order": TARGET_COLUMNS, "arms_predeclared": cfg["arms"], "records": records,
              "source_sha256": sources,
              "note": "Development-screen diagnostic. CatBoost is mixed only at fixed .1 weight; changed thresholds use calibration500 only. Quality and all untouched baseline decisions are exact. Bootstrap is conditional/descriptive, with no model-selection adjustment."}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"records": [{k: row[k] for k in ("seed", "arm", "delta", "conditional_bootstrap95", "quality_binary_changed")} for row in records]}, indent=2))


if __name__ == "__main__":
    main()
