"""Descriptive, label-bound associations for a completed component-render cache."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COLUMNS = [
    "OUTPUT:abstract", "OUTPUT:artifacts", "OUTPUT:intersection", "OUTPUT:lowpoly",
    "OUTPUT:noisy", "OUTPUT:open", "OUTPUT:partial", "OUTPUT:scale", "OUTPUT:set",
    "OUTPUT:simple", "OUTPUT:quality",
]
FEATURE_NAMES = [
    "real_group_count", "overflow_present", "largest_group_area_fraction",
    "overflow_area_fraction", "invisible_group_count", "invisible_group_fraction",
    "best_view_occupancy_min", "best_view_occupancy_median", "best_view_occupancy_max",
    "thinness_min_size_over_max_size",
]


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize_component_payload(value: np.lib.npyio.NpzFile) -> tuple[dict[str, float], bool]:
    """Return fixed, label-blind summary; unavailable objects retain NaN geometry fields."""
    required = {"item_id", "group_available", "group_visible", "group_mask", "slot_area_fraction", "slot_size", "object_available"}
    if not required.issubset(value.files):
        raise ValueError("component NPZ misses required summary fields")
    available = np.asarray(value["group_available"], dtype=np.uint8)
    visible = np.asarray(value["group_visible"], dtype=np.uint8)
    masks = np.asarray(value["group_mask"], dtype=np.uint8)
    areas = np.asarray(value["slot_area_fraction"], dtype=np.float64)
    sizes = np.asarray(value["slot_size"], dtype=np.float64)
    if available.shape != (9,) or visible.shape != (9, 6) or masks.ndim != 4 or masks.shape[:2] != (9, 6) or areas.shape != (9,) or sizes.shape != (9, 3):
        raise ValueError("component NPZ has unexpected fixed-width schema")
    if not np.isin(available, [0, 1]).all() or not np.isin(visible, [0, 1]).all() or not np.isin(masks, [0, 1]).all():
        raise ValueError("component availability/mask is not binary")
    object_available = bool(np.asarray(value["object_available"]).item())
    if not object_available:
        if available.any() or visible.any() or masks.any():
            raise ValueError("unavailable object has nonzero group payload")
        return {name: float("nan") for name in FEATURE_NAMES}, False
    real = available.astype(bool)
    if not real.any():
        raise ValueError("available object has no component groups")
    best = masks.sum(axis=(2, 3), dtype=np.float64).max(axis=1) / float(masks.shape[2] * masks.shape[3])
    invisible = real & ~visible.astype(bool).any(axis=1)
    group_sizes = sizes[real]
    scale = group_sizes.max(axis=1)
    thin = np.divide(group_sizes.min(axis=1), scale, out=np.full(len(scale), np.nan), where=scale > 0)
    finite = np.isfinite(areas[real]).all() and np.isfinite(group_sizes).all() and np.isfinite(best[real]).all()
    if not finite:
        raise ValueError("available component relation metadata is nonfinite")
    summary = {
        "real_group_count": float(real.sum()),
        "overflow_present": float(real[8]),
        "largest_group_area_fraction": float(areas[real].max()),
        "overflow_area_fraction": float(areas[8]) if real[8] else 0.0,
        "invisible_group_count": float(invisible.sum()),
        "invisible_group_fraction": float(invisible.sum() / real.sum()),
        "best_view_occupancy_min": float(best[real].min()),
        "best_view_occupancy_median": float(np.median(best[real])),
        "best_view_occupancy_max": float(best[real].max()),
        "thinness_min_size_over_max_size": float(np.nanmin(thin)) if np.isfinite(thin).any() else float("nan"),
    }
    return summary, True


def describe(values: np.ndarray) -> dict[str, float | int | None]:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"n": int(len(values)), "finite_n": 0, "missing_n": int(len(values)), "mean": None, "q25": None, "median": None, "q75": None}
    return {"n": int(len(values)), "finite_n": int(len(finite)), "missing_n": int(len(values) - len(finite)),
            "mean": float(finite.mean()), "q25": float(np.quantile(finite, .25)), "median": float(np.median(finite)), "q75": float(np.quantile(finite, .75))}


def main(config: dict) -> None:
    for path, expected in config["input_sha256"].items():
        if sha256(path) != expected:
            raise ValueError("pinned input changed: " + path)
    cache = Path(config["component_cache"])
    complete = cache / "complete.json"
    if not complete.exists() or sha256(complete) != config["component_complete_sha256"]:
        raise ValueError("completed component cache is not the pinned resource")
    complete_data = json.loads(complete.read_text())
    if complete_data.get("status") != "completed" or complete_data.get("rows") != 3074 or complete_data.get("labels_read") is not False:
        raise ValueError("component cache is not a completed label-blind 3074 cache")
    complete_records = complete_data.get("records")
    if not isinstance(complete_records, list) or len(complete_records) != 3074:
        raise ValueError("component producer record coverage")
    manifest = json.loads(Path(config["manifest"]).read_text())
    ids = sum((manifest["parts"][part]["ids"] for part in ("train", "calibration", "screen")), [])
    if len(ids) != 3074 or len(set(ids)) != len(ids) or [row.get("item_id") for row in complete_records] != ids:
        raise ValueError("fixed manifest/producer ID order contract")
    producer_records = {row["item_id"]: row for row in complete_records}
    rows, availability = [], []
    for item in ids:
        artifact = cache / "items" / f"{item}.npz"
        if not artifact.exists() or sha256(artifact) != producer_records[item].get("artifact_sha256"):
            raise ValueError("missing or unlinked cache artifact: " + item)
        with np.load(artifact, allow_pickle=False) as value:
            if value["item_id"].item() != item:
                raise ValueError("component artifact ID mismatch: " + item)
            feature, available = summarize_component_payload(value)
        rows.append(feature); availability.append(available)
    matrix = pd.DataFrame(rows, index=ids, columns=FEATURE_NAMES)
    labels = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id")
    if not labels.index.is_unique or not set(ids).issubset(labels.index):
        raise ValueError("label ID coverage")
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy()
    if not np.isfinite(y).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("nonbinary labels")
    with np.load(config["overlap_predictions"], allow_pickle=False) as overlap:
        oid = overlap["item_id"].astype(str).tolist()
        loc = {item: i for i, item in enumerate(oid)}
        if len(loc) != len(oid) or not set(ids).issubset(loc):
            raise ValueError("outer-held error artifact ID coverage")
        if not np.array_equal(overlap["labels"][[loc[item] for item in ids]], y.astype(np.int8)):
            raise ValueError("outer-held labels do not align")
        stack = overlap["stack_binary"][[loc[item] for item in ids]].astype(np.int8)
        folds = overlap["outer_fold"][[loc[item] for item in ids]].astype(np.int8)
    if stack.shape != y.shape or not np.isin(stack, [0, 1]).all() or not np.isin(folds, [0, 1, 2]).all():
        raise ValueError("outer-held stack schema")
    available = np.asarray(availability, dtype=bool)
    result = {"status": "completed_descriptive", "rows": len(ids), "available_objects": int(available.sum()), "unavailable_objects": int((~available).sum()),
              "features": FEATURE_NAMES, "labels": TARGET_COLUMNS, "outer_folds": {str(k): int((folds == k).sum()) for k in range(3)},
              "positive_negative": {}, "outer_held_errors": {}, "limitations": config["limitations"], "input_sha256": config["input_sha256"],
              "component_complete_sha256": config["component_complete_sha256"]}
    for j, target in enumerate(TARGET_COLUMNS):
        result["positive_negative"][target] = {"positive_n": int(y[:, j].sum()), "negative_n": int((1-y[:, j]).sum()),
            "features": {name: {"positive": describe(matrix.loc[y[:, j] == 1, name]), "negative": describe(matrix.loc[y[:, j] == 0, name])} for name in FEATURE_NAMES}}
        fp = (y[:, j] == 0) & (stack[:, j] == 1)
        fn = (y[:, j] == 1) & (stack[:, j] == 0)
        result["outer_held_errors"][target] = {
            "outer_held_prediction_source": "seven_source_error_overlap_r01/output/predictions.npz stack_binary",
            "negative_denominator": int((y[:, j] == 0).sum()), "positive_denominator": int((y[:, j] == 1).sum()),
            "fp_n": int(fp.sum()), "fp_rate_among_negative": float(fp.mean() / max((y[:, j] == 0).mean(), 1e-12)),
            "fn_n": int(fn.sum()), "fn_rate_among_positive": float(fn.mean() / max((y[:, j] == 1).mean(), 1e-12)),
            "features": {name: {"fp": describe(matrix.loc[fp, name]), "non_fp_negative": describe(matrix.loc[(y[:, j] == 0) & ~fp, name]),
                                "fn": describe(matrix.loc[fn, name]), "non_fn_positive": describe(matrix.loc[(y[:, j] == 1) & ~fn, name])} for name in FEATURE_NAMES}}
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=False)
    matrix.to_csv(output / "component_summary.csv", index_label="item_id")
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    main(json.loads(parser.parse_args().config.read_text()))
