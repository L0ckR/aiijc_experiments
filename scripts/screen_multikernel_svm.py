"""Fixed split, calibration-selected SVMs on uncompressed pretrained descriptors."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def visual_descriptor(cache, ids):
    index = pd.Index(pd.read_csv(Path(cache) / "train_ids.csv", dtype=str).item_id)
    position = index.get_indexer(ids)
    if not index.is_unique or (position < 0).any():
        raise ValueError("Incomplete or duplicated visual cache IDs")
    values = np.asarray(np.load(Path(cache) / "train.npy", mmap_mode="r")[position], np.float32)
    if values.shape[1] != 6 or not np.isfinite(values).all():
        raise ValueError("Invalid six-view descriptors")
    blocks = [values.mean(1), values.max(1), values.std(1)]
    blocks = [a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8) for a in blocks]
    return np.concatenate(blocks, axis=1) / np.sqrt(3)


def distances(values, train_count):
    values = np.asarray(values, np.float64)
    norm = (values ** 2).sum(1)
    result = np.maximum(norm[:, None] + norm[None, :train_count] - 2 * values @ values[:train_count].T, 0)
    median = float(np.median(result[:train_count][np.triu_indices(train_count, 1)]))
    if median <= 0 or not np.isfinite(result).all():
        raise ValueError("Invalid training-pair distances")
    return result / median, median


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg["output"])
    if (out / "results.json").exists():
        raise FileExistsError("Use a fresh output directory")
    started = time.monotonic()
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    ids = np.asarray(sum([manifest["parts"][p]["ids"] for p in ("train", "calibration", "screen")], []))
    sizes = [len(manifest["parts"][p]["ids"]) for p in ("train", "calibration", "screen")]
    if sizes != [1553, 500, 1021] or len(set(ids)) != len(ids):
        raise ValueError("Unexpected fixed screen manifest")
    n, nc, ns = sizes
    package = np.load(cfg["package"], allow_pickle=False)
    if not np.array_equal(ids, package["ids"]):
        raise ValueError("Package order differs from fixed manifest")
    y = package["y"].astype(np.int8)
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    if not np.array_equal(y, labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)):
        raise ValueError("Labels do not match package")
    geometry = package["g"].astype(np.float64)
    geometry = np.clip(geometry, -5, 5)
    # Package normalization was fitted on exactly the same training rows.
    ds, ms = distances(visual_descriptor(cfg["siglip_cache"], ids), n)
    dd, md = distances(visual_descriptor(cfg["dino_cache"], ids), n)
    dg, mg = distances(geometry, n)
    margins, rows, choices = {}, [], {}
    for gamma in cfg["gammas"]:
        ks, kd, kg = (np.exp(-gamma * d) for d in (ds, dd, dg))
        kernels = {
            "siglip": ks,
            "siglip_geometry_add": .7 * ks + .3 * kg,
            "siglip_geometry_product": ks * kg,
            "siglip_dino_geometry": .35 * ks + .35 * kd + .3 * kg,
        }
        for arm, kernel in kernels.items():
            for c in cfg["C"]:
                key = f"{arm}_g{gamma}_C{c}"
                pred = np.empty((nc + ns, 11), np.float64)
                supports = []
                for target in range(11):
                    classifier = SVC(kernel="precomputed", C=c, cache_size=256,
                                     class_weight="balanced", tol=1e-3)
                    classifier.fit(kernel[:n], y[:n, target])
                    pred[:, target] = classifier.decision_function(kernel[n:])
                    supports.append(int(classifier.n_support_.sum()))
                # Monotone rank-score mapping; these are not calibrated probabilities.
                score = expit(pred)
                a, rule, threshold, cal = optimize_quality_blend(y[n:n + nc], score[:nc])
                row = {"key": key, "arm": arm, "gamma": gamma, "C": c,
                       "calibration": cal, "quality_alpha": a, "quality_rule": rule,
                       "thresholds": threshold.tolist(), "support_vector_counts": supports}
                rows.append(row)
                margins[key] = pred.astype(np.float32)
                # Screen labels cannot influence the choice.
                if arm not in choices or cal["score"] > choices[arm]["calibration"]["score"]:
                    choices[arm] = row
                print(json.dumps({"key": key, "calibration_score": cal["score"],
                                  "seconds": time.monotonic() - started}), flush=True)
    (out / "locked_calibration_choices.json").write_text(json.dumps(choices, indent=2) + "\n")
    predictions, measured = {}, []
    for arm, row in choices.items():
        score = expit(margins[row["key"]][nc:].astype(np.float64))
        binary = enforce_quality_consistency(score, row["quality_alpha"], row["quality_rule"]) >= row["thresholds"]
        predictions[arm] = binary.astype(np.int8)
        measured.append({"arm": arm, "selected_key": row["key"],
                         "screen_metrics": competition_score(y[n + nc:], binary),
                         "screen_quality_ap": float(average_precision_score(y[n + nc:, -1], score[:, -1])),
                         "per_label_f1": dict(zip(TARGET_COLUMNS, f1_score(y[n + nc:], binary, average=None, zero_division=0).tolist()))})
    np.savez_compressed(out / "decision_margins.npz", ids=ids[n:], labels=y[n:], **margins)
    np.savez_compressed(out / "selected_predictions.npz", ids=ids[n + nc:], labels=y[n + nc:], **predictions)
    sources = [Path(args.config), Path(cfg["manifest"]), Path(cfg["package"]), Path(__file__)]
    result = {"status": "completed", "split_sizes": sizes, "distance_train_medians": {"siglip": ms, "dino": md, "geometry": mg},
              "candidates": rows, "selected_screen": measured, "seconds": time.monotonic() - started,
              "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              "limitations": "Development screen; historical geometry selection used fold1. C/gamma selected using calibration only, not screen. Full descriptors retained but six views summarized by mean/max/std. Sigmoid margins are rank scores, not calibrated probabilities."}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"selected_screen": measured, "seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
