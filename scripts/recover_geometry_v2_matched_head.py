#!/usr/bin/env python3
"""Artifact-only recovery for a failed post-fit geometry-v2 matched head run."""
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

from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2, recipe_to_json
from src.config import TARGET_COLUMNS
from src.metrics import competition_score


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict(model_path: Path, features: np.ndarray) -> np.ndarray:
    model = CatBoostClassifier()
    model.load_model(model_path)
    probability = model.predict_proba(features)
    if isinstance(probability, list):
        probability = np.stack(probability, axis=1)
    probability = np.asarray(probability, dtype=np.float32)
    if probability.shape != (len(features), len(TARGET_COLUMNS)):
        raise ValueError("checkpoint probabilities have unexpected shape")
    return probability


def impute(features: np.ndarray, medians: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    medians = np.asarray(medians, dtype=np.float64)
    if features.ndim != 2 or medians.shape != (features.shape[1],) or not np.isfinite(medians).all():
        raise ValueError("saved imputation contract mismatch")
    output = np.where(np.isfinite(features), features, medians)
    if not np.isfinite(output).all():
        raise ValueError("imputation left non-finite features")
    return output.astype(np.float32)


def per_label(labels: np.ndarray, binary: np.ndarray, probabilities: np.ndarray) -> dict:
    support = labels[:, :10].sum(axis=0)
    total_support = max(int(support.sum()), 1)
    result = {}
    for index, target in enumerate(TARGET_COLUMNS):
        value = float(f1_score(labels[:, index], binary[:, index], zero_division=0))
        result[target] = {
            "f1": value,
            "AP": float(average_precision_score(labels[:, index], probabilities[:, index])),
            "support": int(labels[:, index].sum()),
            "score_contribution": 10.0 * value if index == 10 else 10.0 * value * int(support[index]) / total_support,
        }
    return result


def bootstrap(labels: np.ndarray, candidate: np.ndarray, control: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(1000):
        index = rng.integers(0, len(labels), len(labels))
        values.append(competition_score(labels[index], candidate[index])["score"] - competition_score(labels[index], control[index])["score"])
    return np.quantile(values, [.025, .975]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = Path(config["output"])
    if any((output / name).exists() for name in ("results.json", "predictions.npz", "recovery_results.json")):
        raise FileExistsError("recovery output artifacts must be fresh")
    for path, expected in config["input_sha256"].items():
        if sha256(path) != expected:
            raise ValueError(f"input hash mismatch: {path}")

    manifest = json.loads(Path(config["manifest"]).read_text(encoding="utf-8"))
    ids = np.asarray(sum((manifest["parts"][part]["ids"] for part in ("train", "calibration", "screen")), []))
    if [len(manifest["parts"][part]["ids"]) for part in ("train", "calibration", "screen")] != [1553, 500, 1021] or len(np.unique(ids)) != 3074:
        raise ValueError("fixed manifest split mismatch")
    train, calibration, screen = np.arange(1553), np.arange(1553, 2053), np.arange(2053, 3074)
    source = Path(config["source_report"])
    preprocessing = np.load(source / "preprocessing.npz", allow_pickle=False)
    partial = json.loads((source / "partial_results.json").read_text(encoding="utf-8"))["records"]
    expected_records = {(record["seed"], record["arm"]): record for record in partial}
    expected_keys = {(seed, arm) for seed in config["seeds"] for arm in config["arms"]}
    if set(expected_records) != expected_keys:
        raise ValueError("source partial results do not cover exactly the eight registered checkpoints")
    if preprocessing["training_ids"].astype(str).tolist() != ids[:1553].tolist():
        raise ValueError("source preprocessing training IDs mismatch")

    legacy = pd.read_csv(config["legacy_stat"], dtype={"item_id": str}).set_index("item_id").loc[ids]
    labels = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id").loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    local_cache = np.load(config["global_local_cache"], allow_pickle=False)
    geometry_cache = np.load(config["geometry_v2_cache"], allow_pickle=False)
    if local_cache["item_id"].astype(str).tolist() != ids.tolist() or geometry_cache["item_id"].astype(str).tolist() != ids.tolist():
        raise ValueError("feature cache IDs mismatch")
    base_names = preprocessing["base_columns"].astype(str).tolist()
    local_names = preprocessing["local_columns"].astype(str).tolist()
    geometry_names = preprocessing["geometry_columns"].astype(str).tolist()
    if len(local_names) != 357 or len(geometry_names) != 26 or not all(name.startswith("geom2_") for name in geometry_names):
        raise ValueError("saved feature blocks have unexpected width")
    cache_local_names = local_cache["feature_names"].astype(str).tolist()
    cache_geometry_names = geometry_cache["columns"].astype(str).tolist()
    if set(local_names) != set(name for name in cache_local_names if name.startswith("local_")) or geometry_names != cache_geometry_names:
        raise ValueError("cached feature names differ from source preprocessing")
    base = impute(legacy[base_names].to_numpy(np.float64), preprocessing["base_median"])
    old_local = impute(legacy[local_names].to_numpy(np.float64), preprocessing["legacy_local_median"])
    global_local = impute(local_cache["features"][:, [cache_local_names.index(name) for name in local_names]], preprocessing["global_local_median"])
    affected = preprocessing["affected_global_area_mask"].astype(bool)
    global_local[~affected] = old_local[~affected]
    geometry = impute(geometry_cache["features"], preprocessing["geometry_median"])
    zero_local = np.zeros_like(old_local)
    zero_geometry = np.zeros_like(geometry)
    bases = {"nolocal": np.column_stack([base, zero_local]), "oldglobal": np.column_stack([base, global_local])}
    arms = {f"{base_name}_{geometry_name}": np.column_stack([base_features, geometry_features]) for base_name, base_features in bases.items() for geometry_name, geometry_features in (("geom2_zero", zero_geometry), ("geom2", geometry))}
    if len({value.shape for value in arms.values()}) != 1:
        raise AssertionError("reconstructed arm widths differ")

    output.mkdir(parents=True, exist_ok=True)
    recovered, saved = [], {}
    started = time.monotonic()
    for seed in config["seeds"]:
        for arm, features in arms.items():
            expected = expected_records[(seed, arm)]
            model_path = Path(config["source_models"]) / f"{arm}_seed{seed}.cbm"
            if sha256(model_path) != expected["model_sha256"]:
                raise ValueError(f"checkpoint hash mismatch: {model_path}")
            calibration_probability = predict(model_path, features[calibration])
            recipe = fit_block_calibration_v2(labels[calibration], calibration_probability, calibration_probability[:, :10])
            if recipe_to_json(recipe) != recipe_to_json(expected["calibration"]):
                raise AssertionError(f"calibration recipe replay mismatch: {seed}/{arm}")
            screen_probability = predict(model_path, features[screen])
            binary = apply_block_calibration_v2(screen_probability, screen_probability[:, :10], recipe)
            metrics = competition_score(labels[screen], binary)
            for key in ("quality_f1", "artefacts_f1", "score"):
                if abs(metrics[key] - expected["metrics"][key]) > 1e-12:
                    raise AssertionError(f"partial score replay mismatch {seed}/{arm}/{key}")
            recovered.append({"seed": seed, "arm": arm, "metrics": metrics, "per_label": per_label(labels[screen], binary, screen_probability), "calibration": recipe, "model_sha256": sha256(model_path)})
            saved[f"{arm}_cal_p_{seed}"] = calibration_probability
            saved[f"{arm}_screen_p_{seed}"] = screen_probability
            saved[f"{arm}_screen_b_{seed}"] = binary.astype(np.uint8)

    prior = np.load(config["prior_control_predictions"], allow_pickle=False)
    parity = []
    for seed in config["seeds"]:
        for arm, prior_arm in (("nolocal_geom2_zero", "no_local"), ("oldglobal_geom2_zero", "global_area_local")):
            raw_equal = np.array_equal(saved[f"{arm}_screen_p_{seed}"], prior[f"{prior_arm}_screen_p_{seed}"])
            binary_equal = np.array_equal(saved[f"{arm}_screen_b_{seed}"], prior[f"{prior_arm}_screen_b_{seed}"])
            if not raw_equal or not binary_equal:
                raise AssertionError(f"historical zero-control parity mismatch: {seed}/{arm}")
            parity.append({"seed": seed, "arm": arm, "prior_arm": prior_arm, "raw_probability_array_equal": raw_equal, "binary_array_equal": binary_equal})
    np.savez_compressed(output / "predictions.npz", item_id=ids[screen], labels=labels[screen], **saved)
    paired = []
    for seed in config["seeds"]:
        for base_name in bases:
            candidate, control = saved[f"{base_name}_geom2_screen_b_{seed}"], saved[f"{base_name}_geom2_zero_screen_b_{seed}"]
            paired.append({"seed": seed, "comparison": f"{base_name}_geom2_minus_zero", "delta_score": competition_score(labels[screen], candidate)["score"] - competition_score(labels[screen], control)["score"], "conditional_bootstrap1000_95": bootstrap(labels[screen], candidate, control, 20260908 + seed + (0 if base_name == "oldglobal" else 100)), "changed_cells": int((candidate != control).sum())})
        for suffix in ("geom2_zero", "geom2"):
            candidate, control = saved[f"oldglobal_{suffix}_screen_b_{seed}"], saved[f"nolocal_{suffix}_screen_b_{seed}"]
            paired.append({"seed": seed, "comparison": f"oldglobal_minus_nolocal_{suffix}", "delta_score": competition_score(labels[screen], candidate)["score"] - competition_score(labels[screen], control)["score"], "conditional_bootstrap1000_95": bootstrap(labels[screen], candidate, control, 20261008 + seed + (0 if suffix == "geom2" else 100)), "changed_cells": int((candidate != control).sum())})
    result = {"status": "completed", "recovery_of": config["source_run_id"], "recovered_records": recovered, "historical_zero_control_parity": parity, "paired": paired, "source_sha256": {**{path: sha256(path) for path in config["input_sha256"]}, "runner": sha256(__file__), "config": sha256(args.config), "predictions": sha256(output / "predictions.npz")}, "seconds": time.monotonic() - started, "protocol":"No model fitting. Hash-pinned r01 CBM checkpoints and saved preprocessing reconstruct the original eight arm matrices; recipes and scores must exactly replay partial records before results are written."}
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
