"""Fixed CPU CatBoost comparison of frozen Qwen2/Qwen3 VL descriptors.

This runner intentionally trains no image backbone.  It gates both completed,
label-free caches against one fixed 3074-row manifest before fitting six
CatBoost models (three feature arms times two seeds).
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
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_manifest(path: Path) -> tuple[list[str], dict[str, slice]]:
    parts = json.loads(path.read_text())["parts"]
    names = ("train", "calibration", "screen")
    lengths = [len(parts[name]["ids"]) for name in names]
    ids = sum((parts[name]["ids"] for name in names), [])
    if lengths != [1553, 500, 1021] or len(ids) != 3074 or len(set(ids)) != 3074:
        raise ValueError("Expected the unique fixed 1553/500/1021 manifest")
    return ids, {"train": slice(0, 1553), "calibration": slice(1553, 2053), "screen": slice(2053, 3074)}


def load_vlm(cache: Path, ordered_ids: list[str], width: int, name: str, expected: dict) -> tuple[np.ndarray, dict]:
    complete = cache / "complete.json"
    if not complete.exists():
        raise FileNotFoundError(f"{name} cache has no complete.json: {cache}")
    if sha256(complete) != expected["complete_sha256"]:
        raise ValueError(f"{name} complete.json hash differs from the registered cache")
    metadata = json.loads(complete.read_text())
    for key, value in expected["metadata"].items():
        if metadata.get(key) != value:
            raise ValueError(f"{name} metadata mismatch for {key}: {metadata.get(key)!r} != {value!r}")
    if metadata.get("rows") != 3074 or metadata.get("complete") is False or metadata.get("labels_read") is not False:
        raise ValueError(f"{name} cache must be completed, label-free, and have 3074 rows")
    cache_ids = pd.read_csv(cache / "ids.csv", dtype={"item_id": str})["item_id"]
    positions = pd.Index(cache_ids).get_indexer(ordered_ids)
    if len(cache_ids) != 3074 or not cache_ids.is_unique or np.any(positions < 0):
        raise ValueError(f"{name} IDs do not cover fixed manifest exactly once")
    raw = np.load(cache / "features.npy", mmap_mode="r", allow_pickle=False)
    expected = (3074, 3, width)
    if raw.shape != expected:
        raise ValueError(f"Expected {name} shape {expected}, got {raw.shape}")
    flat = np.asarray(raw[positions], dtype=np.float32).reshape(3074, 3 * width)
    if not np.isfinite(flat).all() or np.any(np.max(np.abs(flat), axis=1) == 0):
        raise ValueError(f"{name} features are nonfinite or contain an all-zero row")
    return flat, metadata


def load_geometry(package_path: Path, ordered_ids: list[str], y: np.ndarray) -> np.ndarray:
    package = np.load(package_path, allow_pickle=False)
    geometry = np.asarray(package["g"], dtype=np.float32)
    if package["ids"].astype(str).tolist() != ordered_ids:
        raise ValueError("Geometry package order differs from fixed manifest")
    if geometry.shape != (3074, 766) or not np.isfinite(geometry).all():
        raise ValueError("Expected finite (3074,766) geometry")
    if not np.array_equal(np.asarray(package["y"], dtype=np.int8), y):
        raise ValueError("Geometry package labels differ under manifest order")
    return geometry


def screen_details(y: np.ndarray, p: np.ndarray, binary: np.ndarray) -> dict:
    return {
        "label_f1": {name: float(f1_score(y[:, i], binary[:, i], zero_division=0)) for i, name in enumerate(TARGET_COLUMNS)},
        "label_ap": {name: float(average_precision_score(y[:, i], p[:, i])) for i, name in enumerate(TARGET_COLUMNS)},
    }


def comparison(candidate: dict, reference: dict) -> dict:
    """Screen-only paired deltas; no value here controls a later choice."""
    return {
        "score": candidate["screen_metrics"]["score"] - reference["screen_metrics"]["score"],
        "quality_f1": candidate["screen_metrics"]["quality_f1"] - reference["screen_metrics"]["quality_f1"],
        "weighted_defect_f1": candidate["screen_metrics"]["artefacts_f1"] - reference["screen_metrics"]["artefacts_f1"],
        "quality_ap": candidate["screen"]["label_ap"][TARGET_COLUMNS[-1]] - reference["screen"]["label_ap"][TARGET_COLUMNS[-1]],
        "per_label_f1": {name: candidate["screen"]["label_f1"][name] - reference["screen"]["label_f1"][name] for name in TARGET_COLUMNS},
        "per_label_ap": {name: candidate["screen"]["label_ap"][name] - reference["screen"]["label_ap"][name] for name in TARGET_COLUMNS},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    output, model_dir = Path(cfg["output"]), Path(cfg["models"])
    if (output / "results.json").exists() or model_dir.exists():
        raise FileExistsError("Measured output/model paths must be fresh")
    started = time.monotonic()
    manifest_path = Path(cfg["split_manifest"])
    ids, splits = ordered_manifest(manifest_path)
    frame = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    if not frame.index.is_unique:
        raise ValueError("labels item_id must be unique")
    y = frame.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    qwen2, qwen2_meta = load_vlm(Path(cfg["qwen2_cache"]), ids, 1536, "Qwen2", cfg["qwen2_expected"])
    qwen3, qwen3_meta = load_vlm(Path(cfg["qwen3_cache"]), ids, 2560, "Qwen3", cfg["qwen3_expected"])
    geometry = load_geometry(Path(cfg["geometry_package"]), ids, y)
    arms = {
        "geometry_only": geometry,
        "qwen2_4608_plus_geometry": np.concatenate([qwen2, geometry], axis=1),
        "qwen3_7680_plus_geometry": np.concatenate([qwen3, geometry], axis=1),
    }
    if {key: value.shape[1] for key, value in arms.items()} != {"geometry_only": 766, "qwen2_4608_plus_geometry": 5374, "qwen3_7680_plus_geometry": 8446}:
        raise AssertionError("Unexpected fixed modality dimensions")
    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True)
    train, calibration, screen = splits["train"], splits["calibration"], splits["screen"]
    raw, binaries, records = {}, {}, []
    for seed in cfg["seeds"]:
        for arm, features in arms.items():
            model = CatBoostClassifier(loss_function="MultiLogloss", iterations=300, depth=5, learning_rate=.05,
                l2_leaf_reg=10, border_count=64, rsm=1.0, random_seed=int(seed), thread_count=4,
                task_type="CPU", verbose=False, allow_writing_files=False)
            model.fit(features[train], y[train])
            probabilities = np.asarray(model.predict_proba(features[calibration.start:]), dtype=np.float32)
            if probabilities.shape != (1521, 11):
                raise ValueError(f"Unexpected probability shape {probabilities.shape}")
            alpha, rule, thresholds, cal_metrics = optimize_quality_blend(y[calibration], probabilities[:500])
            blended = enforce_quality_consistency(probabilities[500:], alpha, rule)
            binary = blended >= thresholds
            key = f"{arm}_seed{seed}"
            model_path = model_dir / f"{key}.cbm"
            model.save_model(model_path)
            raw[key], binaries[f"{key}_binary"] = probabilities, binary.astype(np.uint8)
            metrics = competition_score(y[screen], binary)
            records.append({"arm": arm, "seed": int(seed), "input_dimensions": int(features.shape[1]),
                "calibration": {"method": "optimize_quality_blend", "alpha": float(alpha), "rule": rule,
                    "thresholds": thresholds.tolist(), "metrics": cal_metrics}, "screen_metrics": metrics,
                "screen": screen_details(y[screen], blended, binary), "model_sha256": sha256(model_path)})
            print(json.dumps({"arm": arm, "seed": seed, "score": metrics["score"]}), flush=True)
    index = {(r["arm"], r["seed"]): r for r in records}
    comparisons = {str(seed): {
        "qwen3_minus_qwen2": comparison(index[("qwen3_7680_plus_geometry", seed)], index[("qwen2_4608_plus_geometry", seed)]),
        "qwen3_minus_geometry": comparison(index[("qwen3_7680_plus_geometry", seed)], index[("geometry_only", seed)]),
        "qwen2_minus_geometry": comparison(index[("qwen2_4608_plus_geometry", seed)], index[("geometry_only", seed)]),
    } for seed in cfg["seeds"]}
    prediction_path = output / "primary_predictions.npz"
    np.savez_compressed(prediction_path, calibration_ids=np.asarray(ids[calibration]), calibration_y=y[calibration],
        screen_ids=np.asarray(ids[screen]), screen_y=y[screen], **raw, **binaries)
    result = {"protocol": "Fixed CPU CatBoost screen: 1553 fit / 500 calibration-only / 1021 descriptive screen. No PCA, HPO, or early stopping.",
        "rows": {"train": 1553, "calibration": 500, "screen": 1021}, "records": records, "comparisons": comparisons,
        "runtime_seconds": time.monotonic() - started, "modality": {"qwen2_flat": 4608, "qwen3_flat": 7680, "geometry": 766,
            "qwen2_total": 5374, "qwen3_total": 8446, "rsm": 1.0, "runtime_note": "Qwen3 has 1.57x the Qwen2 flattened feature width; rsm is fixed at 1.0, so runtime is expected to differ by width."},
        "source_sha256": {"runner": sha256(Path(__file__)), "config": sha256(args.config), "manifest": sha256(manifest_path),
            "labels": sha256(Path(cfg["labels"])), "geometry": sha256(Path(cfg["geometry_package"])),
            "qwen2_features": sha256(Path(cfg["qwen2_cache"]) / "features.npy"), "qwen2_ids": sha256(Path(cfg["qwen2_cache"]) / "ids.csv"),
            "qwen3_features": sha256(Path(cfg["qwen3_cache"]) / "features.npy"), "qwen3_ids": sha256(Path(cfg["qwen3_cache"]) / "ids.csv")},
        "qwen_complete_metadata": {"qwen2": qwen2_meta, "qwen3": qwen3_meta}, "primary_predictions_sha256": sha256(prediction_path)}
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
