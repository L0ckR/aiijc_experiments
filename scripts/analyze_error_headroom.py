"""Bounded error/headroom audit over cached current fold-0 predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_probability(path: str, ids: pd.Index) -> np.ndarray:
    columns = [f"p_{target}" for target in TARGET_COLUMNS]
    frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
    if not frame.index.is_unique or not set(ids).issubset(frame.index) or not set(columns).issubset(frame.columns):
        raise ValueError(f"Invalid source alignment: {path}")
    values = frame.loc[ids, columns].to_numpy(float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(f"Invalid source probabilities: {path}")
    return values


def label_stats(y: np.ndarray, pred: np.ndarray) -> list[dict]:
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, average=None, zero_division=0)
    defect_support = support[:-1].sum()
    rows = []
    for j, label in enumerate(TARGET_COLUMNS):
        tp = int(((y[:, j] == 1) & (pred[:, j] == 1)).sum())
        fp = int(((y[:, j] == 0) & (pred[:, j] == 1)).sum())
        fn = int(((y[:, j] == 1) & (pred[:, j] == 0)).sum())
        weight = 1.0 if j == len(TARGET_COLUMNS) - 1 else float(support[j] / defect_support)
        maximum = 10.0 if j == len(TARGET_COLUMNS) - 1 else 10.0 * weight
        contribution = maximum * float(f1[j])
        rows.append({
            "label": label,
            "support": int(support[j]),
            "precision": float(precision[j]),
            "recall": float(recall[j]),
            "f1": float(f1[j]),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "metric_weight": weight,
            "score_contribution": contribution,
            "score_deficit_to_perfect": maximum - contribution,
        })
    return rows


def error_pairs(y: np.ndarray, predictions: dict[str, np.ndarray]) -> dict[str, list[dict]]:
    output: dict[str, list[dict]] = {}
    for left, right in combinations(predictions, 2):
        rows = []
        for j, label in enumerate(TARGET_COLUMNS):
            le = predictions[left][:, j] != y[:, j]
            re = predictions[right][:, j] != y[:, j]
            union = le | re
            rows.append({
                "label": label,
                "left_errors": int(le.sum()),
                "right_errors": int(re.sum()),
                "both_wrong": int((le & re).sum()),
                "left_only_wrong": int((le & ~re).sum()),
                "right_only_wrong": int((~le & re).sum()),
                "error_jaccard": float((le & re).sum() / union.sum()) if union.any() else 0.0,
                "either_correct_oracle_errors": int((le & re).sum()),
            })
        output[f"{left}__{right}"] = rows
    return output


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
        raise ValueError("Unexpected evaluation rows")
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    source_prob = {name: load_probability(path, ids) for name, path in config["sources"].items()}

    saved = np.load(config["stacking_predictions"], allow_pickle=False)
    splits = np.load(config["stacking_splits"], allow_pickle=False)
    if not np.array_equal(saved["item_id"].astype(str), ids.to_numpy(str)) or not np.array_equal(saved["y"], y):
        raise ValueError("Stacking prediction alignment failed")

    stacked_prob = np.stack(list(source_prob.values()), axis=2)
    clipped = np.clip(stacked_prob, 1e-5, 1 - 1e-5)
    logits = np.log(clipped / (1 - clipped))
    available_features = np.column_stack([
        logits.reshape(len(ids), -1),
        stacked_prob.mean(2), stacked_prob.std(2), stacked_prob.min(2), stacked_prob.max(2),
    ])

    seed_results = []
    for seed in config["seeds"]:
        baseline = saved[f"baseline_s{seed}"].astype(np.int8)
        if baseline.shape != y.shape or not set(np.unique(baseline)).issubset({0, 1}):
            raise ValueError("Invalid baseline predictions")
        source_predictions = {name: np.full_like(y, -1) for name in source_prob}
        error_scores = np.full_like(y, np.nan, dtype=float)
        held_seen = np.zeros(len(y), dtype=np.int8)

        for outer in range(3):
            fit = splits[f"o{outer}_s{seed}_fit"]
            cal = splits[f"o{outer}_s{seed}_cal"]
            held = splits[f"o{outer}_s{seed}_held"]
            outer_train = np.concatenate([fit, cal])
            if set(fit) & set(cal) or set(fit) & set(held) or set(cal) & set(held):
                raise ValueError("Split overlap")
            if set(fit) | set(cal) | set(held) != set(range(len(y))):
                raise ValueError("Split coverage")
            held_seen[held] += 1

            for name, probability in source_prob.items():
                alpha, rule, thresholds, _ = optimize_quality_blend(y[cal], probability[cal])
                source_predictions[name][held] = (
                    enforce_quality_consistency(probability[held], alpha, rule) >= thresholds
                ).astype(np.int8)

            baseline_error = (baseline != y).astype(np.int8)
            for j in range(len(TARGET_COLUMNS)):
                if len(np.unique(baseline_error[outer_train, j])) < 2:
                    error_scores[held, j] = float(baseline_error[outer_train, j].mean())
                    continue
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed),
                )
                model.fit(available_features[outer_train], baseline_error[outer_train, j])
                error_scores[held, j] = model.predict_proba(available_features[held])[:, 1]

        if not np.all(held_seen == 1) or any((pred < 0).any() for pred in source_predictions.values()):
            raise ValueError("Incomplete held predictions")

        probes = []
        baseline_error = baseline != y
        for j, label in enumerate(TARGET_COLUMNS):
            truth = baseline_error[:, j].astype(np.int8)
            probes.append({
                "label": label,
                "errors": int(truth.sum()),
                "error_rate": float(truth.mean()),
                "outer_held_error_ap": float(average_precision_score(truth, error_scores[:, j])),
                "outer_held_error_roc_auc": float(roc_auc_score(truth, error_scores[:, j])),
            })

        candidates = {"baseline": baseline, **source_predictions}
        oracle = baseline.copy()
        for prediction in source_predictions.values():
            oracle[prediction == y] = y[prediction == y]

        quality = len(TARGET_COLUMNS) - 1
        quality_error = {
            "tp": int(((y[:, quality] == 1) & (baseline[:, quality] == 1)).sum()),
            "tn": int(((y[:, quality] == 0) & (baseline[:, quality] == 0)).sum()),
            "fp": int(((y[:, quality] == 0) & (baseline[:, quality] == 1)).sum()),
            "fn": int(((y[:, quality] == 1) & (baseline[:, quality] == 0)).sum()),
            "fp_with_true_defect": int(((y[:, quality] == 0) & (baseline[:, quality] == 1) & (y[:, :10].max(1) == 1)).sum()),
            "fn_with_predicted_defect": int(((y[:, quality] == 1) & (baseline[:, quality] == 0) & (baseline[:, :10].max(1) == 1)).sum()),
            "mean_source_quality_probability": {},
        }
        masks = {
            "tp": (y[:, quality] == 1) & (baseline[:, quality] == 1),
            "tn": (y[:, quality] == 0) & (baseline[:, quality] == 0),
            "fp": (y[:, quality] == 0) & (baseline[:, quality] == 1),
            "fn": (y[:, quality] == 1) & (baseline[:, quality] == 0),
        }
        for name, probability in source_prob.items():
            quality_error["mean_source_quality_probability"][name] = {
                group: float(probability[mask, quality].mean()) for group, mask in masks.items()
            }

        method_comparison = []
        for method in ("logistic_same_label", "logistic_cross_label", "catboost_cross_label"):
            prediction = saved[f"{method}_s{seed}"].astype(np.int8)
            method_comparison.append({
                "method": method,
                "metrics": competition_score(y, prediction),
                "delta_from_baseline": competition_score(y, prediction)["score"] - competition_score(y, baseline)["score"],
                "changed_cells_by_label": {
                    TARGET_COLUMNS[j]: int((prediction[:, j] != baseline[:, j]).sum()) for j in range(11)
                },
            })

        seed_results.append({
            "seed": seed,
            "baseline_metrics": competition_score(y, baseline),
            "baseline_per_label": label_stats(y, baseline),
            "quality_errors": quality_error,
            "source_metrics": {name: competition_score(y, pred) for name, pred in source_predictions.items()},
            "pairwise_error_overlap": error_pairs(y, candidates),
            "oracle": {
                "definition": "For each true cell, choose any candidate that is correct; this uses labels and is not deployable.",
                "metrics": competition_score(y, oracle),
                "headroom_over_baseline": competition_score(y, oracle)["score"] - competition_score(y, baseline)["score"],
                "per_label": label_stats(y, oracle),
            },
            "available_feature_error_probe": probes,
            "measured_stack_methods": method_comparison,
        })

    report = {
        "run_id": config["run_id"],
        "rows": len(ids),
        "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "score_formula": "10*F1(quality) + 10*support-weighted-F1(defects)",
        "seed_results": seed_results,
        "source_sha256": {
            **{path: digest(path) for path in config["sources"].values()},
            config["labels"]: digest(config["labels"]),
            config["folds"]: digest(config["folds"]),
            config["stacking_predictions"]: digest(config["stacking_predictions"]),
            config["stacking_splits"]: digest(config["stacking_splits"]),
            config["stacking_results"]: digest(config["stacking_results"]),
        },
        "config_sha256": digest(args.config),
        "script_sha256": digest(__file__),
        "limitations": [
            "All measurements reuse development fold0 and previously selected checkpoints/features.",
            "The cellwise oracle reads true labels and is only an upper bound.",
            "Error-probe discrimination shows feature visibility, not that a safe correction policy improves challenge score.",
        ],
    }
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
