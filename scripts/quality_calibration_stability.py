"""Repeated train-only calibration consensus for current fold-0 quality."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_probability(path: str, ids: pd.Index) -> np.ndarray:
    columns = [f"p_{target}" for target in TARGET_COLUMNS]
    frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
    if not frame.index.is_unique or set(frame.index) != set(ids) or list(frame.columns) != columns:
        raise ValueError(f"Source alignment failed: {path}")
    values = frame.loc[ids, columns].to_numpy(float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(f"Invalid probability: {path}")
    return values


def recipe(y_cal: np.ndarray, raw_cal: np.ndarray) -> dict:
    alpha, rule, thresholds, _ = optimize_quality_blend(y_cal, raw_cal)
    return {"alpha": float(alpha), "rule": rule, "quality_threshold": float(thresholds[-1])}


def apply_recipe(raw: np.ndarray, value: dict) -> np.ndarray:
    adjusted = enforce_quality_consistency(raw, value["alpha"], value["rule"])
    return (adjusted[:, -1] >= value["quality_threshold"]).astype(np.int8)


def qstats(y: np.ndarray, prediction: np.ndarray) -> dict:
    return {
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "tp": int(((y == 1) & (prediction == 1)).sum()),
        "tn": int(((y == 0) & (prediction == 0)).sum()),
        "fp": int(((y == 0) & (prediction == 1)).sum()),
        "fn": int(((y == 1) & (prediction == 0)).sum()),
        "predicted_positive": int(prediction.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(Path(args.config).read_text())

    labels = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv(config["folds"], dtype={"item_id": str}).set_index("item_id")
    if not labels.index.is_unique or not folds.index.is_unique or set(labels.index) != set(folds.index):
        raise ValueError("Label/fold ID contract failed")
    ids = labels.index[folds.loc[labels.index, "fold"].to_numpy() == config["evaluation_fold"]]
    if len(ids) != config["expected_rows"]:
        raise ValueError("Unexpected evaluation row count")
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    siglip = load_probability(config["siglip"], ids)
    dino = load_probability(config["dino"], ids)
    raw = 0.5 * siglip + 0.5 * dino

    current = np.load(config["current_predictions"], allow_pickle=False)
    splits = np.load(config["current_splits"], allow_pickle=False)
    if not np.array_equal(current["item_id"].astype(str), ids.to_numpy(str)) or not np.array_equal(current["y"], y):
        raise ValueError("Current baseline alignment failed")

    pooled: dict[str, np.ndarray] = {}
    records = []
    for primary_seed in config["primary_seeds"]:
        baseline = current[f"baseline_s{primary_seed}"].astype(np.int8)
        pooled[f"baseline_seed{primary_seed}"] = baseline.copy()
        for variant in config["variants"]:
            pooled[f"{variant}_seed{primary_seed}"] = np.full_like(baseline, -1)

        held_seen = np.zeros(len(y), dtype=np.int8)
        for outer in range(3):
            prefix = f"o{outer}_s{primary_seed}"
            fit = splits[prefix + "_fit"]
            original_cal = splits[prefix + "_cal"]
            held = splits[prefix + "_held"]
            outer_train = np.sort(np.concatenate([fit, original_cal]))
            if set(fit) & set(original_cal) or set(fit) & set(held) or set(original_cal) & set(held):
                raise ValueError("Split overlap")
            if set(outer_train) | set(held) != set(range(len(y))):
                raise ValueError("Split coverage")
            held_seen[held] += 1

            calibrations = []
            calibration_indices = []
            calibration_sizes = []
            for repetition, offset in enumerate(config["repetition_seed_offsets"]):
                repetition_seed = primary_seed + offset
                if repetition == 0:
                    cal = original_cal
                else:
                    _, cal = train_test_split(
                        outer_train,
                        test_size=config["inner_calibration_fraction"],
                        random_state=repetition_seed,
                        stratify=y[outer_train, -1],
                    )
                if set(cal) & set(held) or not set(cal).issubset(set(outer_train)):
                    raise ValueError("Calibration leakage")
                calibrations.append(recipe(y[cal], raw[cal]))
                calibration_indices.append(hashlib.sha256(np.asarray(cal, dtype=np.int64).tobytes()).hexdigest())
                calibration_sizes.append(int(len(cal)))

            original_quality = apply_recipe(raw[held], calibrations[0])
            if not np.array_equal(original_quality, baseline[held, -1]):
                raise ValueError("Original same-protocol quality was not reproduced")

            majority_rule = Counter(value["rule"] for value in calibrations).most_common(1)[0][0]
            parameter_recipe = {
                "alpha": float(np.median([value["alpha"] for value in calibrations])),
                "rule": majority_rule,
                "quality_threshold": float(np.median([value["quality_threshold"] for value in calibrations])),
            }
            parameter_prediction = apply_recipe(raw[held], parameter_recipe)
            votes = np.column_stack([apply_recipe(raw[held], value) for value in calibrations])
            vote_prediction = (votes.sum(1) >= 2).astype(np.int8)
            variant_predictions = {
                "parameter_median_majority_rule": parameter_prediction,
                "binary_majority_vote": vote_prediction,
            }
            for variant, quality_prediction in variant_predictions.items():
                key = f"{variant}_seed{primary_seed}"
                pooled[key][held, :10] = baseline[held, :10]
                pooled[key][held, -1] = quality_prediction
                candidate = baseline[held].copy()
                candidate[:, -1] = quality_prediction
                records.append({
                    "outer": outer,
                    "primary_seed": primary_seed,
                    "variant": variant,
                    "held_rows": int(len(held)),
                    "calibration_rows": calibration_sizes,
                    "calibration_index_sha256": calibration_indices,
                    "calibrators": calibrations,
                    "parameter_consensus": parameter_recipe if variant == "parameter_median_majority_rule" else None,
                    "baseline_quality": qstats(y[held, -1], baseline[held, -1]),
                    "candidate_quality": qstats(y[held, -1], quality_prediction),
                    "score_delta": competition_score(y[held], candidate)["score"] - competition_score(y[held], baseline[held])["score"],
                    "changed_quality_rows": int((quality_prediction != baseline[held, -1]).sum()),
                    "changed_defect_cells": int((candidate[:, :10] != baseline[held, :10]).sum()),
                })
        if not np.all(held_seen == 1):
            raise ValueError("Held rows are not a partition")

    rng = np.random.default_rng(config["bootstrap_seed"])
    summaries = []
    for primary_seed in config["primary_seeds"]:
        baseline = pooled[f"baseline_seed{primary_seed}"]
        for variant in config["variants"]:
            candidate = pooled[f"{variant}_seed{primary_seed}"]
            if (candidate < 0).any() or not np.array_equal(candidate[:, :10], baseline[:, :10]):
                raise ValueError("Defect invariant failed")
            deltas = []
            for _ in range(config["bootstrap_replicates"]):
                sample = rng.integers(0, len(y), len(y))
                deltas.append(
                    competition_score(y[sample], candidate[sample])["score"]
                    - competition_score(y[sample], baseline[sample])["score"]
                )
            baseline_metrics = competition_score(y, baseline)
            candidate_metrics = competition_score(y, candidate)
            quality_delta = f1_score(y[:, -1], candidate[:, -1]) - f1_score(y[:, -1], baseline[:, -1])
            score_delta = candidate_metrics["score"] - baseline_metrics["score"]
            if abs(score_delta - 10 * quality_delta) > 1e-12:
                raise ValueError("Quality-only score identity failed")
            summaries.append({
                "primary_seed": primary_seed,
                "variant": variant,
                "baseline_metrics": baseline_metrics,
                "candidate_metrics": candidate_metrics,
                "score_delta": score_delta,
                "quality_f1_delta": quality_delta,
                "baseline_quality": qstats(y[:, -1], baseline[:, -1]),
                "candidate_quality": qstats(y[:, -1], candidate[:, -1]),
                "changed_quality_rows": int((candidate[:, -1] != baseline[:, -1]).sum()),
                "changed_defect_cells": 0,
                "paired_row_bootstrap_95": np.quantile(deltas, [0.025, 0.975]).tolist(),
                "outer_score_deltas": [
                    record["score_delta"] for record in records
                    if record["primary_seed"] == primary_seed and record["variant"] == variant
                ],
            })

    np.savez_compressed(output.with_name("predictions.npz"), item_id=ids.to_numpy(str), y=y, **pooled)
    report = {
        "run_id": config["run_id"],
        "rows": len(ids),
        "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "summaries": summaries,
        "per_outer": records,
        "source_sha256": {
            path: digest(path) for path in (
                config["labels"], config["folds"], config["siglip"], config["dino"],
                config["current_predictions"], config["current_splits"],
            )
        },
        "config_sha256": digest(args.config),
        "script_sha256": digest(__file__),
        "note": "Exploratory reused fold0 follow-up. Consensus variants were fixed before held evaluation; no meta-model was trained and no held result selected a recipe.",
    }
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
