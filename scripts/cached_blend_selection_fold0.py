"""Bounded CPU-only cached OOF blend screen; it never trains or writes models."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_cache(path: Path, ids: pd.Index) -> tuple[np.ndarray, int]:
    frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
    columns = [f"p_{name}" for name in TARGET_COLUMNS]
    if not frame.index.is_unique or not set(ids).issubset(frame.index) or not set(columns).issubset(frame):
        raise ValueError(f"cache does not cover every fold-0 ID: {path}")
    values = frame.loc[ids, columns].to_numpy(np.float64)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f"invalid probability cache: {path}")
    return values, len(frame)


def crossfit(y: np.ndarray, probabilities: np.ndarray, splits):
    prediction = np.zeros_like(y, dtype=np.int8); split_records = []
    for fit, valid in splits:
        alpha, rule, thresholds, _ = optimize_quality_blend(y[fit], probabilities[fit])
        calibrated = enforce_quality_consistency(probabilities[valid], alpha, rule)
        prediction[valid] = calibrated >= thresholds
        split_records.append({"fit_rows": int(len(fit)), "valid_rows": int(len(valid)),
                              "quality_alpha": float(alpha), "quality_rule": rule,
                              "thresholds": thresholds.tolist(),
                              "metrics": competition_score(y[valid], prediction[valid])})
    return prediction, split_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("fresh results path required")
    config = json.loads(args.config.read_text())
    labels = pd.read_csv("data/AIC_data/train.csv", dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv("experiments/baseline_and_other/models/models/folds.csv", dtype={"item_id": str}).set_index("item_id")
    ids = labels.index[folds.loc[labels.index, "fold"].to_numpy() == config["fold"]]
    if len(ids) != config["expected_rows"]:
        raise ValueError("unexpected fold-0 cardinality")
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    splits = calibration_splits(y)
    cache_hashes, cache_rows = {}, {}
    def cached(name: str):
        path = Path(name)
        cache_hashes[str(path)] = sha256(path)
        values, rows = load_cache(path, ids)
        cache_rows[str(path)] = rows
        return values
    baseline_sources = [cached(path) for path in config["baseline"]["sources"]]
    baseline_probability = sum(weight * value for weight, value in zip(config["baseline"]["weights"], baseline_sources))
    recipes = [{"name": "baseline", "probabilities": baseline_probability,
                "sources": config["baseline"]["sources"], "weights": config["baseline"]["weights"]}]
    for candidate in config["candidates"]:
        values = [baseline_probability if path == "__baseline__" else cached(path) for path in candidate["sources"]]
        recipes.append({"name": candidate["name"], "probabilities": sum(weight * value for weight, value in zip(candidate["weights"], values)),
                        "sources": candidate["sources"], "weights": candidate["weights"]})
    outcomes = []
    for recipe in recipes:
        prediction, split_records = crossfit(y, recipe["probabilities"], splits)
        outcomes.append({"name": recipe["name"], "sources": recipe["sources"], "weights": recipe["weights"],
                         "pooled_metrics": competition_score(y, prediction), "split_records": split_records,
                         "prediction": prediction})
    baseline = outcomes[0]
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    for outcome in outcomes:
        outcome["pooled_delta_from_baseline"] = outcome["pooled_metrics"]["score"] - baseline["pooled_metrics"]["score"]
        outcome["split_deltas"] = [record["metrics"]["score"] - base["metrics"]["score"]
                                   for record, base in zip(outcome["split_records"], baseline["split_records"])]
        if outcome is baseline:
            outcome["conditional_bootstrap_95"] = [0.0, 0.0]
        else:
            deltas = []
            for _ in range(config["bootstrap"]["replicates"]):
                row = rng.integers(0, len(y), len(y))
                deltas.append(competition_score(y[row], outcome["prediction"][row])["score"] -
                              competition_score(y[row], baseline["prediction"][row])["score"])
            outcome["conditional_bootstrap_95"] = np.quantile(deltas, [.025, .975]).tolist()
    # Keep cross-fitted labels until every bootstrap comparison has read the
    # baseline.  The sidecar allows score recomputation without recalibration.
    prediction_path = args.output.with_name(args.output.stem + "_predictions.npz")
    np.savez_compressed(
        prediction_path,
        item_id=ids.to_numpy(dtype=str),
        **{outcome["name"]: outcome["prediction"] for outcome in outcomes},
    )
    for outcome in outcomes:
        del outcome["prediction"]
    results = {"run_id": config["run_id"], "execution": "CPU cached calculation only; no model training",
               "rows": len(ids), "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
               "fold_sha256": sha256(Path("experiments/baseline_and_other/models/models/folds.csv")),
               "cache_sha256": cache_hashes, "cache_rows_before_fold0_alignment": cache_rows,
               "calibration": config["calibration"],
               "bootstrap": config["bootstrap"], "outcomes": outcomes,
               "crossfit_predictions_npz": str(prediction_path),
               "crossfit_predictions_npz_sha256": sha256(prediction_path),
               "decision": "exploratory ranking only; no leaderboard or independent-generalization claim"}
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
