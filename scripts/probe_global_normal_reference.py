"""CPU-only global DINO reference-bank diagnostic for quality retrieval."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


QUALITY = "OUTPUT:quality"
KS = (1, 5, 20)


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unit(values):
    values = np.asarray(values, dtype=np.float32)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or (norm <= 0).any():
        raise ValueError("Descriptors must be finite and nonzero")
    return values / norm


def object_descriptors(raw):
    if raw.ndim != 3 or raw.shape[1] != 6:
        raise ValueError("Expected [objects, 6, descriptor] frozen cache")
    # Fixed global descriptor: mean six existing view descriptors, then L2 normalize.
    return unit(np.asarray(raw, dtype=np.float32).mean(axis=1))


def top_similarities(query, reference, kmax):
    values, indices = [], []
    for start in range(0, len(query), 256):
        similarity = query[start:start + 256] @ reference.T
        order = np.argsort(-similarity, axis=1, kind="stable")[:, :kmax]
        values.append(np.take_along_axis(similarity, order, axis=1))
        indices.append(order)
    return np.concatenate(values, axis=0), np.concatenate(indices, axis=0)


def retrieval_features(query, good_bank, low_bank):
    good, good_indices = top_similarities(query, good_bank, max(KS))
    low, low_indices = top_similarities(query, low_bank, max(KS))
    columns, values = [], []
    for name, sims in (("good", good), ("low", low)):
        for k in KS:
            columns.append(f"{name}_cosine_top{k}")
            values.append(sims[:, :k].mean(axis=1))
            columns.append(f"{name}_distance_top{k}")
            values.append(1.0 - sims[:, :k].mean(axis=1))
    for k in KS:
        columns.append(f"good_minus_low_cosine_top{k}")
        values.append(good[:, :k].mean(axis=1) - low[:, :k].mean(axis=1))
    return np.column_stack(values).astype(np.float32), columns, good, low, good_indices, low_indices


def binary_metrics(y, probability, threshold):
    prediction = probability >= threshold
    return {
        "average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "positive_count": int(y.sum()),
        "predicted_positive_count": int(prediction.sum()),
        "threshold": float(threshold),
    }


def calibration_threshold(y, probability):
    candidates = np.unique(probability)
    scores = np.asarray([f1_score(y, probability >= threshold, zero_division=0) for threshold in candidates])
    # First maximum is a deterministic conservative tie-break because candidates ascend.
    return float(candidates[np.flatnonzero(scores == scores.max())[0]]), float(scores.max())


def stratum_diagnostics(labels, query_ids, score, feature, feature_names):
    records = []
    for target in labels.columns:
        y = labels[target].to_numpy(np.int8)
        if y.min() == y.max():
            auc = ap = None
        else:
            auc = float(roc_auc_score(y, score))
            ap = float(average_precision_score(y, score))
        records.append({
            "target": target,
            "positive_count": int(y.sum()),
            "quality_probability_ap": ap,
            "quality_probability_auc": auc,
            "quality_probability_mean_positive": float(score[y == 1].mean()) if y.any() else None,
            "quality_probability_mean_negative": float(score[y == 0].mean()) if (~y.astype(bool)).any() else None,
            "good_minus_low_top20_mean_positive": float(feature[y == 1, feature_names.index("good_minus_low_cosine_top20")].mean()) if y.any() else None,
            "good_minus_low_top20_mean_negative": float(feature[y == 0, feature_names.index("good_minus_low_cosine_top20")].mean()) if (~y.astype(bool)).any() else None,
        })
    return records


def coverage(sims, indices, bank_ids):
    # Reference coverage describes how much of each fixed label-specific bank is retrieved.
    top1 = indices[:, 0]
    used = np.unique(top1)
    return {
        "bank_rows": int(len(bank_ids)),
        "top1_unique_references": int(len(used)),
        "top1_reference_coverage": float(len(used) / len(bank_ids)),
        "top1_cosine_quantiles": dict(zip(["min", "median", "p95", "max"], np.quantile(sims[:, 0], [0, .5, .95, 1]).tolist())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg["report"])
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    cache = Path(cfg["cache"])
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    parts = manifest["parts"]
    part_ids = {name: np.asarray(parts[name]["ids"], dtype=str) for name in ("train", "calibration", "screen")}
    query_ids = np.concatenate([part_ids["train"], part_ids["calibration"], part_ids["screen"]])
    if len(np.unique(query_ids)) != len(query_ids):
        raise ValueError("Manifest parts must be mutually disjoint")
    ids = pd.read_csv(cache / "train_ids.csv", dtype={"item_id": str}).item_id.to_numpy(str)
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")["fold"]
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    if not pd.Index(ids).is_unique or not folds.index.is_unique or not labels.index.is_unique:
        raise ValueError("Unique ID contract failed")
    if set(ids) != set(folds.index) or set(ids) != set(labels.index):
        raise ValueError("Cache, folds, and labels must have identical ID coverage")
    if not (folds.loc[part_ids["train"]] == 2).all() or not (folds.loc[np.concatenate([part_ids["calibration"], part_ids["screen"]])] == 1).all():
        raise ValueError("Fixed manifest fold contract failed")

    reference_mask = (folds.loc[ids].to_numpy() == 2) & ~pd.Index(ids).isin(query_ids)
    reference_ids = ids[reference_mask]
    if set(reference_ids) & set(query_ids):
        raise ValueError("Reference bank overlaps manifest query IDs")
    query_pos = pd.Index(ids).get_indexer(query_ids)
    if (query_pos < 0).any() or len(reference_ids) <= max(KS):
        raise ValueError("Missing queries or insufficient references")
    raw = np.load(cache / "train.npy", mmap_mode="r")
    if raw.shape != (len(ids), 6, cfg["descriptor_width"]):
        raise ValueError("Unexpected frozen DINO cache shape")
    descriptor = object_descriptors(raw)
    reference_labels = labels.loc[reference_ids, QUALITY].to_numpy(np.int8)
    good_ids, low_ids = reference_ids[reference_labels == 1], reference_ids[reference_labels == 0]
    if min(len(good_ids), len(low_ids)) <= max(KS):
        raise ValueError("Both label-specific banks need at least top20 rows")
    reference_pos = np.flatnonzero(reference_mask)
    good_bank = descriptor[reference_pos[reference_labels == 1]]
    low_bank = descriptor[reference_pos[reference_labels == 0]]
    feature, feature_names, good_sims, low_sims, good_indices, low_indices = retrieval_features(descriptor[query_pos], good_bank, low_bank)
    if not np.isfinite(feature).all():
        raise ValueError("Retrieval features must be finite")

    lengths = {name: len(value) for name, value in part_ids.items()}
    offsets = {"train": (0, lengths["train"]), "calibration": (lengths["train"], lengths["train"] + lengths["calibration"]), "screen": (lengths["train"] + lengths["calibration"], len(query_ids))}
    y = labels.loc[query_ids, QUALITY].to_numpy(np.int8)
    train_slice = slice(*offsets["train"])
    cal_slice = slice(*offsets["calibration"])
    screen_slice = slice(*offsets["screen"])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=20260907))
    model.fit(feature[train_slice], y[train_slice])
    probability = model.predict_proba(feature)[:, 1]
    threshold, calibration_f1 = calibration_threshold(y[cal_slice], probability[cal_slice])
    screen_labels = labels.loc[query_ids[screen_slice], [name for name in labels.columns if name.startswith("OUTPUT:")]]
    result = {
        "id": cfg["id"], "status": "completed", "execution": {"cpu_only": True, "gpu": False, "threads": 2},
        "method": "Frozen DINO global descriptor: mean six views then L2 normalize; exact cosine retrieval into separately labelled fold2 good/low reference banks; L2 logistic quality probe fitted only on manifest train.",
        "split": {"manifest": cfg["manifest"], "counts": lengths, "original_folds": {"train": 2, "calibration": 1, "screen": 1}, "reference_rule": "all original fold2 IDs excluding every manifest ID"},
        "checks": {"query_ids_unique": True, "reference_query_overlap": 0, "reference_all_original_fold2": bool((folds.loc[reference_ids] == 2).all()), "descriptor_shape": list(raw.shape), "feature_shape": list(feature.shape)},
        "banks": {"quality_good": coverage(good_sims, good_indices, good_ids), "quality_low": coverage(low_sims, low_indices, low_ids)},
        "features": {"names": feature_names, "train_feature_mean": dict(zip(feature_names, feature[train_slice].mean(axis=0).astype(float))), "model": {"kind": "StandardScaler + LogisticRegression", "C": 1.0, "class_weight": None}},
        "calibration": {"rows": lengths["calibration"], "objective": "quality F1", "threshold": threshold, "best_f1": calibration_f1},
        "screen_quality": binary_metrics(y[screen_slice], probability[screen_slice], threshold),
        "screen_defect_strata": stratum_diagnostics(screen_labels, query_ids[screen_slice], probability[screen_slice], feature[screen_slice], feature_names),
        "source_sha256": {str(path): sha256(path) for path in [cache / "train.npy", cache / "train_ids.csv", Path(cfg["manifest"]), Path(cfg["folds"]), Path(cfg["labels"]), Path(args.config), Path(__file__)]},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "seconds": time.monotonic() - started, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "note": "Feature-only retrieval feasibility diagnostic. Threshold is selected on calibration only. The fixed screen is reused development evidence; this does not estimate leaderboard performance or an incremental score gain."
    }
    np.savez_compressed(out / "screen_predictions.npz", item_id=query_ids[screen_slice], quality=y[screen_slice], probability=probability[screen_slice], retrieval_features=feature[screen_slice], feature_names=np.asarray(feature_names))
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"screen_quality": result["screen_quality"], "bank_rows": {key: value["bank_rows"] for key, value in result["banks"].items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
