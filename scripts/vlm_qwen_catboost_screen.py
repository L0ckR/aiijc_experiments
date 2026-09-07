"""Fixed CPU CatBoost screen for direct frozen Qwen2-VL vectors plus geometry.

The two arms differ only by concatenating all 3*1536 Qwen features.  No PCA,
feature search, early stopping, or screen-driven choice is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_manifest(path: Path) -> tuple[dict, list[str], dict[str, slice]]:
    manifest = json.loads(path.read_text())
    parts = manifest["parts"]
    names = ("train", "calibration", "screen")
    ids = sum((parts[name]["ids"] for name in names), [])
    if [len(parts[name]["ids"]) for name in names] != [1553, 500, 1021]:
        raise ValueError("Expected fixed 1553/500/1021 manifest")
    if len(ids) != 3074 or len(ids) != len(set(ids)):
        raise ValueError("Manifest IDs must be 3074 unique rows")
    return manifest, ids, {"train": slice(0, 1553), "calibration": slice(1553, 2053), "screen": slice(2053, 3074)}


def load_qwen(cache: Path, ordered_ids: list[str]) -> tuple[np.ndarray, dict]:
    metadata = json.loads((cache / "complete.json").read_text())
    if metadata.get("rows") != 3074 or metadata.get("complete") is False:
        raise ValueError("Qwen cache is not a completed 3074-row cache")
    cache_ids = pd.read_csv(cache / "ids.csv", dtype={"item_id": str})["item_id"]
    positions = pd.Index(cache_ids).get_indexer(ordered_ids)
    if not cache_ids.is_unique or np.any(positions < 0) or len(cache_ids) != 3074:
        raise ValueError("Qwen cache IDs do not cover the manifest exactly once")
    raw = np.load(cache / "features.npy", mmap_mode="r", allow_pickle=False)
    if raw.shape != (3074, 3, 1536):
        raise ValueError(f"Expected Qwen shape (3074,3,1536), got {raw.shape}")
    flattened = np.asarray(raw[positions], dtype=np.float32).reshape(3074, 4608)
    if not np.isfinite(flattened).all() or np.any(np.max(np.abs(flattened), axis=1) == 0):
        raise ValueError("Qwen vectors are nonfinite or contain all-zero rows")
    return flattened, metadata


def load_geometry(package_path: Path, ordered_ids: list[str], y: np.ndarray) -> np.ndarray:
    package = np.load(package_path, allow_pickle=False)
    package_ids = package["ids"].astype(str).tolist()
    geometry = np.asarray(package["g"], dtype=np.float32)
    if package_ids != ordered_ids:
        raise ValueError("SAM geometry package ID order differs from fixed manifest")
    if geometry.shape != (3074, 766) or not np.isfinite(geometry).all():
        raise ValueError("Expected finite pre-cleaned fullmask geometry (3074,766)")
    if not np.array_equal(np.asarray(package["y"], dtype=np.int8), y):
        raise ValueError("SAM package labels differ from labels.csv under manifest order")
    return geometry


def label_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {name: float(f1_score(y_true[:, index], y_pred[:, index], zero_division=0))
            for index, name in enumerate(TARGET_COLUMNS)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output, model_dir = Path(config["output"]), Path(config["models"])
    if (output / "results.json").exists() or model_dir.exists():
        raise FileExistsError("Measured result and model paths must be fresh for this fixed screen")
    started = time.monotonic()
    manifest_path = Path(config["split_manifest"])
    _, ordered_ids, splits = ordered_manifest(manifest_path)
    frame = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id")
    if not frame.index.is_unique:
        raise ValueError("labels item_id must be unique")
    y = frame.loc[ordered_ids, TARGET_COLUMNS].to_numpy(np.int8)
    qwen, qwen_metadata = load_qwen(Path(config["qwen_cache"]), ordered_ids)
    geometry = load_geometry(Path(config["geometry_package"]), ordered_ids, y)
    arms = {"geometry_only": geometry, "qwen4608_plus_geometry": np.concatenate([qwen, geometry], axis=1)}
    if arms["qwen4608_plus_geometry"].shape[1] != 5374:
        raise AssertionError("Direct Qwen + geometry dimensionality must be 5374")
    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True)
    raw_predictions: dict[str, np.ndarray] = {}
    binary_predictions: dict[str, np.ndarray] = {}
    records: list[dict] = []
    train, calibration, screen = splits["train"], splits["calibration"], splits["screen"]
    for seed in config["seeds"]:
        for arm, features in arms.items():
            model = CatBoostClassifier(
                loss_function="MultiLogloss", iterations=300, depth=5, learning_rate=0.05,
                l2_leaf_reg=10, border_count=64, random_seed=int(seed), thread_count=4,
                task_type="CPU", verbose=False, allow_writing_files=False,
            )
            model.fit(features[train], y[train])
            probabilities = np.asarray(model.predict_proba(features[calibration.start:]), dtype=np.float32)
            if probabilities.shape != (1521, len(TARGET_COLUMNS)):
                raise ValueError(f"Unexpected MultiLogloss probability shape {probabilities.shape}")
            alpha, rule, thresholds, calibration_metrics = optimize_quality_blend(y[calibration], probabilities[:500])
            blended = enforce_quality_consistency(probabilities[500:], alpha, rule)
            binary = blended >= thresholds
            metrics = competition_score(y[screen], binary)
            key = f"{arm}_seed{seed}"
            raw_predictions[key] = probabilities
            binary_predictions[f"{key}_binary"] = binary.astype(np.uint8)
            model_path = model_dir / f"{key}.cbm"
            model.save_model(model_path)
            records.append({
                "arm": arm, "seed": int(seed), "input_dimensions": int(features.shape[1]),
                "calibration": {"method": "optimize_quality_blend", "alpha": float(alpha), "rule": rule,
                                "thresholds": thresholds.tolist(), "metrics_reused_for_threshold_selection": calibration_metrics},
                "screen_metrics": metrics, "screen_label_f1": label_f1(y[screen], binary),
                "model_sha256": sha256(model_path),
            })
            print(json.dumps({"arm": arm, "seed": seed, "screen_metrics": metrics}), flush=True)
    by_key = {(r["arm"], r["seed"]): r for r in records}
    deltas = {str(seed): by_key[("qwen4608_plus_geometry", seed)]["screen_metrics"]["score"] - by_key[("geometry_only", seed)]["screen_metrics"]["score"] for seed in config["seeds"]}
    np.savez_compressed(output / "primary_predictions.npz", screen_ids=np.asarray(ordered_ids[screen]), screen_y=y[screen],
                        calibration_ids=np.asarray(ordered_ids[calibration]), calibration_y=y[calibration], **raw_predictions, **binary_predictions)
    result = {
        "protocol": "Fixed screen; CatBoost fit only on 1553 train rows; per-arm calibration-only optimize_quality_blend on 500 rows; screen is descriptive and was not used to choose parameters.",
        "rows": {"train": 1553, "calibration": 500, "screen": 1021}, "records": records,
        "delta_qwen4608_plus_geometry_minus_geometry_only": deltas,
        "mean_delta": float(np.mean(list(deltas.values()))), "seconds": time.monotonic() - started,
        "source_sha256": {"manifest": sha256(manifest_path), "labels": sha256(Path(config["labels"])),
                          "qwen_features": sha256(Path(config["qwen_cache"]) / "features.npy"),
                          "qwen_ids": sha256(Path(config["qwen_cache"]) / "ids.csv"),
                          "geometry_package": sha256(Path(config["geometry_package"]))},
        "qwen_complete_metadata": qwen_metadata,
        "primary_predictions_sha256": sha256(output / "primary_predictions.npz"),
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"mean_delta": result["mean_delta"], "seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
