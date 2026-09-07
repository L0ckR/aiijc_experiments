"""CPU-only rank and cross-calibration diagnostics for the assembled SigLIP OOF."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rank_metrics(y, p):
    return {
        "support": int(y.sum()), "prevalence": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, p)) if y.any() else None,
        "probability_q10_q50_q90": np.quantile(p, [0.1, 0.5, 0.9]).tolist(),
    }


def binary_rows(y, pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, average=None, zero_division=0
    )
    total_defect_support = max(int(support[:-1].sum()), 1)
    rows = {}
    for j, label in enumerate(TARGET_COLUMNS):
        tp = int(((y[:, j] == 1) & (pred[:, j] == 1)).sum())
        fp = int(((y[:, j] == 0) & (pred[:, j] == 1)).sum())
        fn = int(((y[:, j] == 1) & (pred[:, j] == 0)).sum())
        if j == 10:
            contribution = 10 * float(f1[j])
            deficit = 10 * (1 - float(f1[j]))
        else:
            weight = int(support[j]) / total_defect_support
            contribution = 10 * weight * float(f1[j])
            deficit = 10 * weight * (1 - float(f1[j]))
        rows[label] = {
            "support": int(support[j]), "tp": tp, "fp": fp, "fn": fn,
            "precision": float(precision[j]), "recall": float(recall[j]), "f1": float(f1[j]),
            "score_contribution": contribution, "score_deficit_from_perfect": deficit,
        }
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    cfg = json.loads(config_path.read_text())
    out = Path(cfg["output"])
    assert not (out / "results.json").exists()
    started = time.monotonic()

    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")
    source = pd.read_csv(cfg["oof"], dtype={"item_id": str}).set_index("item_id")
    assert labels.index.is_unique and folds.index.is_unique and source.index.is_unique
    assert set(source.index) == set(labels.index) == set(folds.index)
    ids = labels.index.to_numpy(str)
    fold = folds.loc[ids, "fold"].to_numpy(int)
    assert set(fold) == {0, 1, 2}
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    p = source.loc[ids, ["p_" + c for c in TARGET_COLUMNS]].to_numpy(float)
    assert p.shape == y.shape == (8964, 11) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()

    # Exact assembly audit: each component must contain only its original fold and equal the assembled rows.
    assembly = []
    for item in cfg["assembly_sources"]:
        frame = pd.read_csv(item["path"], dtype={"item_id": str}).set_index("item_id")
        expected = ids[fold == item["fold"]]
        assert frame.index.is_unique and set(frame.index) == set(expected)
        component = frame.loc[expected, ["p_" + c for c in TARGET_COLUMNS]].to_numpy(float)
        assert np.array_equal(component, source.loc[expected, ["p_" + c for c in TARGET_COLUMNS]].to_numpy(float))
        assembly.append({"fold": item["fold"], "rows": len(frame), "path": item["path"], "sha256": sha(item["path"])})

    raw_by_label = {}
    for j, label_name in enumerate(TARGET_COLUMNS):
        per_fold = {str(k): rank_metrics(y[fold == k, j], p[fold == k, j]) for k in range(3)}
        auc = [per_fold[str(k)]["auroc"] for k in range(3)]
        ap = [per_fold[str(k)]["average_precision"] for k in range(3)]
        raw_by_label[label_name] = {
            "pooled": rank_metrics(y[:, j], p[:, j]), "per_original_fold": per_fold,
            "auroc_range_across_original_folds": float(max(auc) - min(auc)),
            "average_precision_range_across_original_folds": float(max(ap) - min(ap)),
        }

    predictions = np.full_like(y, -1)
    seen = np.zeros(len(y), np.int8)
    split_arrays = {}
    crosscal_parts = []
    for outer, (cal, held) in enumerate(calibration_splits(y)):
        assert not set(cal) & set(held)
        alpha, rule, threshold, cal_metrics = optimize_quality_blend(y[cal], p[cal])
        held_probability = enforce_quality_consistency(p[held], alpha, rule)
        held_pred = (held_probability >= threshold).astype(np.int8)
        predictions[held] = held_pred
        seen[held] += 1
        split_arrays[f"outer{outer}_cal"] = cal
        split_arrays[f"outer{outer}_held"] = held
        crosscal_parts.append({
            "outer": outer, "cal_rows": len(cal), "held_rows": len(held),
            "disjoint": True, "alpha": alpha, "rule": rule,
            "thresholds": dict(zip(TARGET_COLUMNS, map(float, threshold))),
            "calibration_metrics": cal_metrics,
            "held_metrics": competition_score(y[held], held_pred),
            "held_per_label": binary_rows(y[held], held_pred),
            "held_support_source": "y[held] only; calibration optimization used y[cal] only",
        })
    assert (seen == 1).all() and np.isin(predictions, [0, 1]).all()

    original_fold_calibration = []
    for original_fold in range(3):
        ix = np.flatnonzero(fold == original_fold)
        alpha, rule, threshold, same_rows_metrics = optimize_quality_blend(y[ix], p[ix])
        original_fold_calibration.append({
            "fold": original_fold, "rows": len(ix), "alpha": alpha, "rule": rule,
            "thresholds": dict(zip(TARGET_COLUMNS, map(float, threshold))),
            "same_rows_tuned_metrics_descriptive_only": same_rows_metrics,
            "note": "Uses this original fold's own labels only to describe calibration drift; not an evaluation score."
        })
    threshold_drift = {}
    for label_name in TARGET_COLUMNS:
        values = [row["thresholds"][label_name] for row in original_fold_calibration]
        threshold_drift[label_name] = {
            "values_fold0_fold1_fold2": values, "range": float(max(values) - min(values)),
            "mean": float(np.mean(values)), "std": float(np.std(values)),
        }

    pooled_metrics = competition_score(y, predictions)
    pooled_per_label = binary_rows(y, predictions)
    # Purely descriptive uncertainty rankings; every label remains reported above.
    rank_instability = sorted(TARGET_COLUMNS, key=lambda c: raw_by_label[c]["average_precision_range_across_original_folds"], reverse=True)
    threshold_instability = sorted(TARGET_COLUMNS, key=lambda c: threshold_drift[c]["range"], reverse=True)
    deficit_order = sorted(TARGET_COLUMNS, key=lambda c: pooled_per_label[c]["score_deficit_from_perfect"], reverse=True)
    protocol_files = [entry["head_config"] for entry in cfg["source_protocols"]] + [entry["finetune_config"] for entry in cfg["source_protocols"]]
    result = {
        "run_id": cfg["run_id"], "rows": len(ids), "ids_exact_alignment": True,
        "assembly_exact": assembly, "raw_rank_metrics": raw_by_label,
        "crosscalibration": {
            "splitter": "MultilabelStratifiedKFold(3, shuffle=True, random_state=2026)",
            "pooled_metrics": pooled_metrics, "pooled_per_label": pooled_per_label,
            "parts": crosscal_parts, "all_rows_held_exactly_once": True,
        },
        "original_fold_calibration_drift_descriptive": {
            "recipes": original_fold_calibration, "threshold_drift": threshold_drift,
        },
        "uncertainty_summary": {
            "largest_average_precision_ranges": [{"label": c, "range": raw_by_label[c]["average_precision_range_across_original_folds"]} for c in rank_instability[:5]],
            "largest_threshold_ranges": [{"label": c, "range": threshold_drift[c]["range"]} for c in threshold_instability[:5]],
            "largest_pooled_score_deficits": [{"label": c, "deficit": pooled_per_label[c]["score_deficit_from_perfect"], "fp": pooled_per_label[c]["fp"], "fn": pooled_per_label[c]["fn"]} for c in deficit_order[:5]],
        },
        "source_protocols": cfg["source_protocols"],
        "protocol_heterogeneity": cfg["protocol_heterogeneity"],
        "source_sha256": {
            cfg["oof"]: sha(cfg["oof"]), cfg["labels"]: sha(cfg["labels"]), cfg["folds"]: sha(cfg["folds"]),
            **{item["path"]: sha(item["path"]) for item in cfg["assembly_sources"]},
            **{path: sha(path) for path in protocol_files},
            str(config_path): sha(config_path), str(Path(__file__)): sha(__file__),
        },
        "seconds": time.monotonic() - started,
        "limitation": "OOF excludes each row from gradient fitting, but each base head/fine-tune checkpoint was selected using its own held fold. Source protocols are heterogeneous. This is development evidence, not nested crossfit, independent validation, or an LB estimate.",
    }
    np.savez_compressed(out / "predictions.npz", item_id=ids, y=y, raw_probabilities=p,
                        crosscalibrated_predictions=predictions, original_fold=fold)
    np.savez_compressed(out / "splits.npz", **split_arrays)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"pooled": pooled_metrics, "uncertainty_summary": result["uncertainty_summary"]}, indent=2))


if __name__ == "__main__":
    main()
