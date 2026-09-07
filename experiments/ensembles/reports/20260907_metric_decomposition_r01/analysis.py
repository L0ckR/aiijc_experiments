from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMNS


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int | float]:
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"support": int(np.sum(y_true)), "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def consistency(labels: np.ndarray) -> dict[str, int | float]:
    no_defects = np.sum(labels[:, :-1], axis=1) == 0
    quality = labels[:, -1].astype(bool)
    mismatch = quality != no_defects
    return {
        "rows": int(len(labels)),
        "quality_positive": int(np.sum(quality)),
        "no_defects": int(np.sum(no_defects)),
        "consistent": int(np.sum(~mismatch)),
        "mismatch": int(np.sum(mismatch)),
        "consistency_rate": float(np.mean(~mismatch)),
        "quality_1_with_any_defect": int(np.sum(quality & ~no_defects)),
        "quality_0_with_no_defects": int(np.sum(~quality & no_defects)),
    }


def decompose(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    supports = np.sum(y_true[:, :-1], axis=0).astype(int)
    support_total = int(np.sum(supports))
    labels = {}
    defect_weighted_f1 = 0.0
    for index, name in enumerate(TARGET_COLUMNS):
        row = confusion(y_true[:, index], y_pred[:, index])
        if index < len(TARGET_COLUMNS) - 1:
            weight = int(supports[index]) / support_total
            contribution = 10.0 * weight * row["f1"]
            row.update({"support_weight_within_defect_block": weight,
                        "effective_score_coefficient": 10.0 * weight,
                        "score_contribution": contribution})
            defect_weighted_f1 += weight * row["f1"]
        else:
            row.update({"support_weight_within_defect_block": None,
                        "effective_score_coefficient": 10.0,
                        "score_contribution": 10.0 * row["f1"]})
        labels[name] = row
    quality_f1 = labels[TARGET_COLUMNS[-1]]["f1"]
    score = 10.0 * (quality_f1 + defect_weighted_f1)
    contribution_sum = sum(row["score_contribution"] for row in labels.values())
    return {
        "quality_f1": quality_f1,
        "defect_weighted_f1": defect_weighted_f1,
        "score": score,
        "score_contribution_sum": contribution_sum,
        "additivity_error": contribution_sum - score,
        "defect_support_total": support_total,
        "per_label": labels,
    }


def prediction_consistency(prediction: np.ndarray) -> dict[str, int | float]:
    no_predicted_defects = np.sum(prediction[:, :-1], axis=1) == 0
    predicted_quality = prediction[:, -1].astype(bool)
    mismatch = predicted_quality != no_predicted_defects
    return {
        "rows": int(len(prediction)),
        "consistent": int(np.sum(~mismatch)),
        "contradictions": int(np.sum(mismatch)),
        "contradiction_rate": float(np.mean(mismatch)),
        "predicted_quality_1_with_any_predicted_defect": int(np.sum(predicted_quality & ~no_predicted_defects)),
        "predicted_quality_0_with_no_predicted_defects": int(np.sum(~predicted_quality & no_predicted_defects)),
    }


def defect_support_table(labels: np.ndarray) -> dict:
    supports = np.sum(labels[:, :-1], axis=0).astype(int)
    total = int(np.sum(supports))
    return {
        "support_total": total,
        "labels": {
            name: {
                "support": int(support),
                "support_weight_within_defect_block": float(support / total),
                "effective_score_coefficient": float(10.0 * support / total),
            }
            for name, support in zip(TARGET_COLUMNS[:-1], supports)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for key in ("source_results", "source_predictions", "labels", "folds"):
        path = Path(config[key])
        if sha256(path) != config[key + "_sha256"]:
            raise ValueError("input hash mismatch: " + key)
    source = json.loads(Path(config["source_results"]).read_text())
    labels_frame = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id")
    folds_frame = pd.read_csv(config["folds"], dtype={"item_id": str}).set_index("item_id")
    if not labels_frame.index.is_unique or not folds_frame.index.is_unique or set(labels_frame.index) != set(folds_frame.index):
        raise ValueError("label/fold ID contract mismatch")
    ids = labels_frame.index[folds_frame.loc[labels_frame.index, "fold"].to_numpy() == config["evaluation_fold"]]
    if len(ids) != config["expected_rows"]:
        raise ValueError("unexpected evaluation cardinality")
    full_y = labels_frame.loc[:, TARGET_COLUMNS].to_numpy(np.int8)
    y = labels_frame.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    outcomes = []
    with np.load(config["source_predictions"], allow_pickle=False) as saved:
        if saved["item_id"].tolist() != ids.tolist():
            raise ValueError("prediction ID order mismatch")
        expected = {row["name"] for row in source["outcomes"]}
        if set(saved.files) != expected | {"item_id"}:
            raise ValueError("prediction recipe inventory mismatch")
        baseline = None
        for source_row in source["outcomes"]:
            name = source_row["name"]
            prediction = saved[name].astype(np.int8)
            if prediction.shape != y.shape or not set(np.unique(prediction)).issubset({0, 1}):
                raise ValueError("invalid binary prediction: " + name)
            metrics = decompose(y, prediction)
            if abs(metrics["score"] - source_row["pooled_metrics"]["score"]) > 1e-12:
                raise ValueError("source score mismatch: " + name)
            if baseline is None:
                baseline = metrics
            for label in TARGET_COLUMNS:
                current = metrics["per_label"][label]
                reference = baseline["per_label"][label]
                current["delta_from_baseline"] = {
                    field: current[field] - reference[field]
                    for field in ("tp", "fp", "fn", "precision", "recall", "f1", "score_contribution")
                }
            forced = prediction.copy()
            forced[:, -1] = (np.sum(prediction[:, :-1], axis=1) == 0).astype(np.int8)
            forced_metrics = decompose(y, forced)
            outcomes.append({
                "name": name,
                "source_reported_score": source_row["pooled_metrics"]["score"],
                "source_reported_delta_from_baseline": source_row["pooled_delta_from_baseline"],
                "decomposition": metrics,
                "logical_forcing_diagnostic": {
                    "before": prediction_consistency(prediction),
                    "after": prediction_consistency(forced),
                    "forced_decomposition": forced_metrics,
                    "score_delta": forced_metrics["score"] - metrics["score"],
                    "quality_f1_delta": forced_metrics["quality_f1"] - metrics["quality_f1"],
                    "defect_weighted_f1_delta": forced_metrics["defect_weighted_f1"] - metrics["defect_weighted_f1"],
                    "interpretation": "Diagnostic only; forcing uses predicted defect decisions and is evaluated after the existing cross-fit thresholds."
                }
            })
    baseline_score = outcomes[0]["decomposition"]["score"]
    for row in outcomes:
        row["independent_score_delta_from_baseline"] = row["decomposition"]["score"] - baseline_score
    fold_support = outcomes[0]["decomposition"]["per_label"]
    report = {
        "schema": "challenge.metric-decomposition.v1",
        "run_id": config["run_id"],
        "execution": "CPU read-only decomposition of immutable cached binary predictions; no training, GPU, Colab, or network",
        "inputs": {key: {"path": config[key], "sha256": config[key + "_sha256"]}
                   for key in ("source_results", "source_predictions", "labels", "folds")},
        "label_consistency": {"full_train": consistency(full_y), "evaluation_fold0": consistency(y)},
        "metric_definition": {
            "formula": config["metric"],
            "quality_block_coefficient": 10.0,
            "defect_block_coefficient": 10.0,
            "weighting": "Each defect label weight is its positive support divided by the sum of positive supports across the ten defects. Rows with multiple defects contribute to multiple supports.",
            "full_train_support_weights": defect_support_table(full_y),
            "fold0_defect_support_total": outcomes[0]["decomposition"]["defect_support_total"],
            "fold0_support_weights": {label: {key: fold_support[label][key] for key in ("support", "support_weight_within_defect_block", "effective_score_coefficient")}
                                      for label in TARGET_COLUMNS[:-1]},
            "mathematical_effect": "A one-point F1 increase for defect j changes total score by 10*support_j/sum_support; quality F1 has coefficient 10 independently of quality support. Thus common noisy/simple defects dominate the defect half, while rare intersection/scale have small direct score coefficients.",
            "probability_caveat": "Even when ground-truth quality equals no defects exactly, P(no defects) is not generally the product of marginal no-defect probabilities unless defect events are conditionally independent. Binary forcing can also propagate any defect false positive into a quality false negative."
        },
        "outcomes": outcomes,
        "verification": {
            "recipes": len(outcomes),
            "rows": len(y),
            "all_source_scores_exact": True,
            "all_score_contributions_additive_within_1e-12": all(abs(row["decomposition"]["additivity_error"]) <= 1e-12 for row in outcomes),
            "quality_definition_exact_on_full_train": consistency(full_y)["mismatch"] == 0,
            "quality_definition_exact_on_fold0": consistency(y)["mismatch"] == 0
        }
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
