#!/usr/bin/env python3
"""Fixed matched CatBoost ablation for the corrected 26-column geometry-v2 block."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, f1_score

from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_probabilities(model, features: np.ndarray) -> np.ndarray:
    probability = model.predict_proba(features)
    if isinstance(probability, list):
        probability = np.stack(probability, axis=1)
    probability = np.asarray(probability, dtype=np.float32)
    if probability.shape != (len(features), len(TARGET_COLUMNS)):
        raise ValueError("CatBoost probabilities have unexpected shape")
    return probability


def impute_from_train(features: np.ndarray, train_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    medians = np.nanmedian(features[train_index], axis=0)
    medians[~np.isfinite(medians)] = 0.0
    output = np.where(np.isfinite(features), features, medians)
    if not np.isfinite(output).all():
        raise ValueError("imputation left non-finite features")
    return output.astype(np.float32), medians.astype(np.float64)


def per_label(labels: np.ndarray, binary: np.ndarray, probabilities: np.ndarray) -> dict:
    support = labels[:, :10].sum(axis=0)
    total_support = max(int(support.sum()), 1)
    result = {}
    for index, target in enumerate(TARGET_COLUMNS):
        f1 = float(f1_score(labels[:, index], binary[:, index], zero_division=0))
        contribution = 10.0 * f1 if index == 10 else 10.0 * f1 * int(support[index]) / total_support
        result[target] = {
            "f1": f1,
            "AP": float(average_precision_score(labels[:, index], probabilities[:, index])),
            "support": int(labels[:, index].sum()),
            "score_contribution": contribution,
        }
    return result


def conditional_bootstrap(labels: np.ndarray, candidate: np.ndarray, control: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    deltas = np.empty(1000, dtype=np.float64)
    for draw in range(len(deltas)):
        index = rng.integers(0, len(labels), size=len(labels))
        deltas[draw] = competition_score(labels[index], candidate[index])["score"] - competition_score(labels[index], control[index])["score"]
    return np.quantile(deltas, [.025, .975]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output, models = Path(config["output"]), Path(config["models"])
    if any((output / name).exists() for name in ("partial_results.json", "results.json", "predictions.npz", "preprocessing.npz")) or models.exists():
        raise FileExistsError("output artifacts and models path must be fresh")
    for path, expected in config["input_sha256"].items():
        if sha256(path) != expected:
            raise ValueError(f"input hash mismatch: {path}")

    manifest = json.loads(Path(config["manifest"]).read_text(encoding="utf-8"))
    part_names = ("train", "calibration", "screen")
    ids = sum((manifest["parts"][part]["ids"] for part in part_names), [])
    if [len(manifest["parts"][part]["ids"]) for part in part_names] != [1553, 500, 1021] or len(ids) != len(set(ids)):
        raise ValueError("manifest must be the fixed train1553/cal500/screen1021 split")
    train_index = np.arange(1553)
    calibration_index = np.arange(1553, 2053)
    screen_index = np.arange(2053, 3074)

    legacy = pd.read_csv(config["legacy_stat"], dtype={"item_id": str}).set_index("item_id").loc[ids]
    labels = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id").loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    local_cache = np.load(config["global_local_cache"], allow_pickle=False)
    geometry_cache = np.load(config["geometry_v2_cache"], allow_pickle=False)
    if local_cache["item_id"].astype(str).tolist() != ids or geometry_cache["item_id"].astype(str).tolist() != ids:
        raise ValueError("cache IDs must exactly match the fixed manifest order")
    local_names = local_cache["feature_names"].astype(str).tolist()
    canonical_local = sorted(name for name in local_names if name.startswith("local_"))
    if len(canonical_local) != 357 or len(set(canonical_local)) != 357:
        raise ValueError("expected exactly 357 global-area local columns")
    numeric = [name for name in legacy if pd.api.types.is_numeric_dtype(legacy[name])]
    old_local_names = sorted(name for name in numeric if name.startswith("local_"))
    base_names = [name for name in numeric if not name.startswith("local_")]
    if set(old_local_names) != set(canonical_local):
        raise ValueError("legacy and global-area local feature names differ")
    geometry_names = geometry_cache["columns"].astype(str).tolist()
    geometry = np.asarray(geometry_cache["features"], dtype=np.float64)
    if len(geometry_names) != 26 or len(set(geometry_names)) != 26 or not all(name.startswith("geom2_") for name in geometry_names):
        raise ValueError("expected 26 unique geom2 columns")

    base, base_median = impute_from_train(legacy[base_names].to_numpy(np.float64), train_index)
    old_local, old_local_median = impute_from_train(legacy[canonical_local].to_numpy(np.float64), train_index)
    local_indexes = [local_names.index(name) for name in canonical_local]
    global_local, global_local_median = impute_from_train(local_cache["features"][:, local_indexes], train_index)
    # Preserve exact legacy local values for rows without historical triangle sampling;
    # then oldglobal versus nolocal is the previously declared control contrast.
    affected = legacy["tri_sampled"].to_numpy(np.float64) > 0.0
    global_local[~affected] = old_local[~affected]
    geometry, geometry_median = impute_from_train(geometry, train_index)
    zero_local = np.zeros_like(old_local)
    zero_geometry = np.zeros_like(geometry)
    bases = {
        "nolocal": np.column_stack([base, zero_local]),
        "oldglobal": np.column_stack([base, global_local]),
    }
    arms = {
        f"{base_name}_{geometry_name}": np.column_stack([base_features, geometry_features])
        for base_name, base_features in bases.items()
        for geometry_name, geometry_features in (("geom2_zero", zero_geometry), ("geom2", geometry))
    }
    if len({features.shape for features in arms.values()}) != 1:
        raise AssertionError("all matched arms must have equal feature width")

    output.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True)
    np.savez_compressed(
        output / "preprocessing.npz",
        training_ids=np.asarray(ids[:1553]),
        base_columns=np.asarray(base_names),
        local_columns=np.asarray(canonical_local),
        geometry_columns=np.asarray(geometry_names),
        base_median=base_median,
        legacy_local_median=old_local_median,
        global_local_median=global_local_median,
        geometry_median=geometry_median,
        zero_local_median=np.zeros_like(old_local_median),
        zero_geometry_median=np.zeros_like(geometry_median),
        affected_global_area_mask=affected.astype(np.uint8),
    )
    saved, records = {}, []
    started = time.monotonic()
    for seed in config["seeds"]:
        for arm, features in arms.items():
            model = CatBoostClassifier(
                loss_function="MultiLogloss", iterations=300, depth=6, learning_rate=.05,
                l2_leaf_reg=10, random_strength=.5, random_seed=seed, thread_count=int(config["threads"]),
                allow_writing_files=False, verbose=False,
            )
            model.fit(features[train_index], labels[train_index])
            calibration_probability = model_probabilities(model, features[calibration_index])
            recipe = fit_block_calibration_v2(labels[calibration_index], calibration_probability, calibration_probability[:, :10])
            screen_probability = model_probabilities(model, features[screen_index])
            screen_binary = apply_block_calibration_v2(screen_probability, screen_probability[:, :10], recipe)
            model_path = models / f"{arm}_seed{seed}.cbm"
            model.save_model(model_path)
            metrics = competition_score(labels[screen_index], screen_binary)
            record = {
                "seed": seed, "arm": arm, "metrics": metrics,
                "per_label": per_label(labels[screen_index], screen_binary, screen_probability),
                "calibration": recipe, "training_ids": ids[:1553], "model_sha256": sha256(model_path),
            }
            records.append(record)
            saved[f"{arm}_cal_p_{seed}"] = calibration_probability
            saved[f"{arm}_screen_p_{seed}"] = screen_probability
            saved[f"{arm}_screen_b_{seed}"] = screen_binary.astype(np.uint8)
            (output / "partial_results.json").write_text(json.dumps({"records": records}, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(output / "predictions.npz", item_id=np.asarray(ids[screen_index]), labels=labels[screen_index], **saved)
    paired = []
    for seed in config["seeds"]:
        for base_name in bases:
            candidate = saved[f"{base_name}_geom2_screen_b_{seed}"]
            control = saved[f"{base_name}_geom2_zero_screen_b_{seed}"]
            paired.append({
                "seed": seed, "comparison": f"{base_name}_geom2_minus_zero",
                "delta_score": competition_score(labels[screen_index], candidate)["score"] - competition_score(labels[screen_index], control)["score"],
                "conditional_bootstrap1000_95": conditional_bootstrap(labels[screen_index], candidate, control, 20260908 + seed + (0 if base_name == "oldglobal" else 100)),
                "changed_cells": int((candidate != control).sum()),
            })
        for suffix in ("geom2_zero", "geom2"):
            oldglobal = saved[f"oldglobal_{suffix}_screen_b_{seed}"]
            nolocal = saved[f"nolocal_{suffix}_screen_b_{seed}"]
            paired.append({
                "seed": seed, "comparison": f"oldglobal_minus_nolocal_{suffix}",
                "delta_score": competition_score(labels[screen_index], oldglobal)["score"] - competition_score(labels[screen_index], nolocal)["score"],
                "conditional_bootstrap1000_95": conditional_bootstrap(labels[screen_index], oldglobal, nolocal, 20261008 + seed + (0 if suffix == "geom2" else 100)),
                "changed_cells": int((oldglobal != nolocal).sum()),
            })
    result = {
        "status": "completed", "records": records, "paired": paired,
        "source_sha256": {**{path: sha256(path) for path in config["input_sha256"]}, "runner": sha256(__file__), "config": sha256(args.config), "preprocessing": sha256(output / "preprocessing.npz")},
        "seconds": time.monotonic() - started,
        "protocol": "Four equal-width CatBoost arms: oldglobal or nolocal base, each with 26 train-imputed geom2 columns or 26 zeros; fixed seeds and separate-block v2 calibration on cal500 only.",
        "limitations": ["Development screen is reused; this is a matched ablation, not an independent production gain or test export."],
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
