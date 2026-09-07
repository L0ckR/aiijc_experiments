"""Bounded fold-0 screen of k=5 semantic-neighbor features for quality."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def best_threshold(y, probability):
    # Exact deterministic calibration search; held labels never enter this function.
    candidates = np.r_[np.nextafter(probability.min(), -np.inf), np.unique(probability),
                       np.nextafter(probability.max(), np.inf)]
    scores = np.array([f1_score(y, probability >= t, zero_division=0) for t in candidates])
    best = np.flatnonzero(scores == scores.max())
    # Stable central tie break avoids an arbitrary extreme threshold.
    chosen = best[np.argmin(np.abs(candidates[best] - 0.5))]
    return float(candidates[chosen]), float(scores[chosen])


def paired_ci(y, candidate, reference, seed, repeats=2000):
    rng = np.random.default_rng(seed + 20260907)
    n = len(y)
    delta = np.empty(repeats)
    for i in range(repeats):
        ix = rng.integers(0, n, n)
        delta[i] = 10 * (f1_score(y[ix], candidate[ix], zero_division=0)
                         - f1_score(y[ix], reference[ix], zero_division=0))
    return np.quantile(delta, [0.025, 0.975]).tolist()


def qstats(y, pred):
    p, r, f, support = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    return {
        "f1": float(f), "precision": float(p), "recall": float(r),
        "support": int((y == 1).sum()), "tp": int(((y == 1) & (pred == 1)).sum()),
        "fp": int(((y == 0) & (pred == 1)).sum()),
        "fn": int(((y == 1) & (pred == 0)).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    out = Path(cfg["output"])
    models = Path(cfg["models"])
    assert not (out / "results.json").exists()
    models.mkdir(parents=True, exist_ok=False)

    current = np.load(cfg["current_predictions"])
    splits = np.load(cfg["current_splits"])
    ids = current["item_id"].astype(str)
    y = current["y"].astype(np.int8)
    assert y.shape == (3003, 11) and len(np.unique(ids)) == len(ids)

    sources = []
    for path in cfg["prediction_sources"]:
        frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
        assert frame.index.is_unique and set(ids).issubset(frame.index)
        values = frame.loc[ids, ["p_" + c for c in TARGET_COLUMNS]].to_numpy(float)
        assert values.shape == (3003, 11) and np.isfinite(values).all()
        assert ((values >= 0) & (values <= 1)).all()
        sources.append(values)
    probability = np.stack(sources, axis=2)
    clipped = np.clip(probability, 1e-5, 1 - 1e-5)
    logits = np.log(clipped / (1 - clipped))
    base = np.column_stack([
        logits.reshape(len(ids), -1), probability.mean(2), probability.std(2),
        probability.min(2), probability.max(2),
    ])
    assert base.shape == (3003, 77)

    neighbor_columns = []
    neighbor_values = []
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")
    for encoder, csv_path, npz_path in cfg["neighbor_sources"]:
        table = pd.read_csv(csv_path, dtype={"item_id": str}).set_index("item_id")
        assert table.index.is_unique and set(table.index) == set(ids)
        table = table.loc[ids]
        archive = np.load(npz_path)
        assert np.array_equal(archive["query_ids"].astype(str), ids)
        train_ids = archive["train_ids"].astype(str)
        assert not (set(ids) & set(train_ids))
        assert set(folds.loc[train_ids, "fold"].astype(int)) <= {1, 2}
        cols = ["quality_knn5_positive_fraction", "nn1_cosine"]
        neighbor_values.append(table[cols].to_numpy(float))
        neighbor_columns.extend([f"{encoder}_{c}" for c in cols])
    neighbor = np.column_stack(neighbor_values)
    assert neighbor.shape == (3003, 4) and np.isfinite(neighbor).all()
    augmented = np.column_stack([base, neighbor])

    outputs = {}
    raw = {"item_id": ids, "y": y, "neighbor_features": neighbor}
    records = []
    started = time.monotonic()
    for seed in cfg["seeds"]:
        original = current[f"baseline_s{seed}"].astype(np.int8)
        assert original.shape == y.shape
        for variant, features in (("control77", base), ("neighbor81", augmented)):
            assembled = original.copy()
            held_raw = np.zeros(len(ids), dtype=float)
            held_seen = np.zeros(len(ids), dtype=np.int8)
            for outer in range(3):
                fit = splits[f"o{outer}_s{seed}_fit"]
                cal = splits[f"o{outer}_s{seed}_cal"]
                held = splits[f"o{outer}_s{seed}_held"]
                assert not (set(fit) & set(cal) or set(fit) & set(held) or set(cal) & set(held))
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.1, max_iter=1500, random_state=seed),
                )
                model.fit(features[fit], y[fit, -1])
                p_cal = model.predict_proba(features[cal])[:, 1]
                p_held = model.predict_proba(features[held])[:, 1]
                threshold, cal_f1 = best_threshold(y[cal, -1], p_cal)
                q_held = (p_held >= threshold).astype(np.int8)
                assembled[held, -1] = q_held
                held_raw[held] = p_held
                held_seen[held] += 1
                model_path = models / f"{variant}_outer{outer}_seed{seed}.joblib"
                joblib.dump(model, model_path)
                records.append({
                    "variant": variant, "outer": outer, "seed": seed,
                    "fit_rows": int(len(fit)), "cal_rows": int(len(cal)),
                    "held_rows": int(len(held)), "threshold": threshold,
                    "calibration_quality_f1": cal_f1,
                    "held_quality": qstats(y[held, -1], q_held),
                    "model": str(model_path),
                })
            assert np.all(held_seen == 1)
            assert np.array_equal(assembled[:, :10], original[:, :10])
            key = f"{variant}_s{seed}"
            outputs[key] = assembled
            raw[key] = held_raw
        outputs[f"original_baseline_s{seed}"] = original

    pooled = []
    for seed in cfg["seeds"]:
        original = outputs[f"original_baseline_s{seed}"]
        for variant in ("control77", "neighbor81"):
            pred = outputs[f"{variant}_s{seed}"]
            reference = outputs[f"control77_s{seed}"]
            metrics = competition_score(y, pred)
            original_metrics = competition_score(y, original)
            reference_metrics = competition_score(y, reference)
            pooled.append({
                "variant": variant, "seed": seed, "metrics": metrics,
                "quality": qstats(y[:, -1], pred[:, -1]),
                "delta_from_matched_control": float(metrics["score"] - reference_metrics["score"]),
                "delta_from_original_fixed_block_baseline": float(metrics["score"] - original_metrics["score"]),
                "paired_ci95_vs_control": paired_ci(y[:, -1], pred[:, -1], reference[:, -1], seed),
                "paired_ci95_vs_original": paired_ci(y[:, -1], pred[:, -1], original[:, -1], seed + 100),
                "quality_cell_changes_vs_control": int((pred[:, -1] != reference[:, -1]).sum()),
                "quality_cell_changes_vs_original": int((pred[:, -1] != original[:, -1]).sum()),
            })

    np.savez_compressed(out / "predictions.npz", item_id=ids, y=y, **outputs)
    np.savez_compressed(out / "raw_quality_probabilities.npz", **raw)
    np.savez_compressed(out / "splits.npz", **{k: splits[k] for k in splits.files})
    source_paths = ([cfg["current_predictions"], cfg["current_splits"], cfg["labels"], cfg["folds"]]
                    + cfg["prediction_sources"]
                    + [p for row in cfg["neighbor_sources"] for p in row[1:]])
    result = {
        "run_id": cfg["run_id"], "rows": len(ids),
        "feature_schemas": {
            "control77": "33 source logits + per-label source mean/std/min/max",
            "neighbor81_added": neighbor_columns,
        },
        "reference_contract": "Neighbor labels come only from folds 1/2; query fold0 IDs are excluded from reference IDs.",
        "fixed_defect_invariant": True, "per_outer_seed": records, "pooled": pooled,
        "seconds": time.monotonic() - started,
        "source_sha256": {p: digest(p) for p in source_paths},
        "config_sha256": digest(cfg_path), "script_sha256": digest(__file__),
        "decision": "No held-based variant selection; assess neighbor81 only against its matched control on both prespecified seeds.",
        "limitation": "Fold0 development screen using previously selected base checkpoints and labeled fold1/2 reference neighbors; it is not independent validation or an LB estimate.",
    }
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(pooled, indent=2), flush=True)


if __name__ == "__main__":
    main()
