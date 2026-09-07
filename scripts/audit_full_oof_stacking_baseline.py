"""Recompute the full-OOF stacking reference with source names, never positions."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


RUN = ROOT / "experiments/ensembles/reports/20260907_full_oof_stacking_r01"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    config_path = RUN / "config.json"
    results_path = RUN / "results.json"
    predictions_path = RUN / "raw_held_predictions.npz"
    output_path = RUN / "baseline_correction.json"
    if output_path.exists():
        raise FileExistsError(output_path)

    config = json.loads(config_path.read_text())
    historical = json.loads((ROOT / config["historical_weight_source"]).read_text())
    if not np.array_equal(np.asarray(config["historical_weights"]), np.asarray(historical["weights"])):
        raise ValueError("Configured weights differ from the pinned historical recipe")

    canonical = {
        "models/oof_image.csv": "experiments/baseline_and_other/models/models/oof_image.csv",
        "models_runA/oof_image.csv": "experiments/baseline_and_other/models/models_runA/oof_image.csv",
        "models/oof_geometry.csv": "experiments/baseline_and_other/models/models/oof_geometry.csv",
        "models_runB/oof_image.csv": "experiments/ensembles/models/models_runB/oof_image.csv",
    }
    expected_sources = [canonical[path] for path in historical["sources"]]
    if not set(expected_sources).issubset(config["sources"]):
        raise ValueError("Historical source set is unavailable")

    labels = pd.read_csv(ROOT / config["labels"], dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv(ROOT / config["folds"], dtype={"item_id": str}).set_index("item_id")
    if not labels.index.is_unique or not folds.index.is_unique or set(labels.index) != set(folds.index):
        raise ValueError("Label/fold ID contract failed")
    ids = labels.index
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    columns = [f"p_{target}" for target in TARGET_COLUMNS]

    source_arrays: dict[str, np.ndarray] = {}
    source_hashes: dict[str, str] = {}
    for relative in config["sources"]:
        path = ROOT / relative
        frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
        if not frame.index.is_unique or set(frame.index) != set(ids) or list(frame.columns) != columns:
            raise ValueError(f"Source contract failed: {relative}")
        values = frame.loc[ids, columns].to_numpy(float)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"Probability contract failed: {relative}")
        source_arrays[relative] = values
        source_hashes[relative] = sha256(path)

    weights = np.asarray(historical["weights"], dtype=float)
    if weights.shape != (len(TARGET_COLUMNS), len(expected_sources)) or not np.allclose(weights.sum(1), 1):
        raise ValueError("Historical weight contract failed")
    reference_raw = sum(source_arrays[source] * weights[:, i] for i, source in enumerate(expected_sources))

    saved = np.load(predictions_path, allow_pickle=False)
    if not np.array_equal(saved["item_id"].astype(str), ids.to_numpy(str)) or not np.array_equal(saved["y"], y):
        raise ValueError("Saved prediction ID/label contract failed")
    if not np.array_equal(saved["fold"], folds.loc[ids, "fold"].to_numpy()):
        raise ValueError("Saved fold contract failed")

    rng = np.random.default_rng(20260907)
    methods: list[dict] = []
    corrected_references: dict[str, dict] = {}
    for seed in (42, 43):
        reference = np.full_like(y, -1)
        candidates = {kind: np.full_like(y, -1) for kind in ("logistic", "catboost")}
        split_metrics: dict[str, list] = {kind: [] for kind in candidates}
        calibration = []
        for outer in (0, 1, 2):
            prefix = f"o{outer}_s{seed}"
            meta_fit = saved[prefix + "_meta_fit"]
            cal = saved[prefix + "_cal"]
            held = saved[prefix + "_held"]
            if set(meta_fit) & set(cal) or set(meta_fit) & set(held) or set(cal) & set(held):
                raise ValueError("Split overlap")
            if set(meta_fit) | set(cal) != set(np.flatnonzero(saved["fold"] != outer)):
                raise ValueError("Outer-train coverage failed")
            if set(held) != set(np.flatnonzero(saved["fold"] == outer)):
                raise ValueError("Outer-held coverage failed")

            alpha, rule, thresholds, _ = optimize_quality_blend(y[cal], reference_raw[cal])
            ref_pred = (enforce_quality_consistency(reference_raw[held], alpha, rule) >= thresholds).astype(np.int8)
            reference[held] = ref_pred
            calibration.append({
                "outer_fold": outer,
                "calibration_rows": int(len(cal)),
                "held_rows": int(len(held)),
                "alpha": float(alpha),
                "rule": rule,
                "thresholds": thresholds.tolist(),
                "metrics": competition_score(y[held], ref_pred),
            })
            for kind in candidates:
                pred = saved[prefix + f"_{kind}_pred"]
                candidates[kind][held] = pred
                split_metrics[kind].append({
                    "outer_fold": outer,
                    "candidate": competition_score(y[held], pred),
                    "corrected_reference": competition_score(y[held], ref_pred),
                    "delta": competition_score(y[held], pred)["score"]
                    - competition_score(y[held], ref_pred)["score"],
                })

        if (reference < 0).any() or any((pred < 0).any() for pred in candidates.values()):
            raise ValueError("Incomplete pooled predictions")
        reference_metrics = competition_score(y, reference)
        corrected_references[str(seed)] = {
            "metrics": reference_metrics,
            "calibration": calibration,
        }
        for kind, pred in candidates.items():
            metrics = competition_score(y, pred)
            deltas = []
            for _ in range(1000):
                sample = rng.integers(0, len(y), len(y))
                deltas.append(
                    competition_score(y[sample], pred[sample])["score"]
                    - competition_score(y[sample], reference[sample])["score"]
                )
            methods.append({
                "method": kind,
                "seed": seed,
                "metrics": metrics,
                "corrected_reference_metrics": reference_metrics,
                "delta": metrics["score"] - reference_metrics["score"],
                "split_metrics": split_metrics[kind],
                "paired_row_bootstrap_95": np.quantile(deltas, [0.025, 0.975]).tolist(),
            })

    report = {
        "status": "corrected",
        "scope": "Reference calibration and deltas only; saved stacking models and predictions are unchanged.",
        "defect": {
            "original_config_source_order": config["sources"],
            "historical_weight_source_order": historical["sources"],
            "explanation": "The original runner multiplied the first four configured arrays positionally, swapping runB and geometry relative to the historical weight recipe.",
        },
        "corrected_reference_source_order": expected_sources,
        "corrected_references": corrected_references,
        "methods": methods,
        "source_sha256": source_hashes,
        "provenance_sha256": {
            "config.json": sha256(config_path),
            "results.json": sha256(results_path),
            "raw_held_predictions.npz": sha256(predictions_path),
            "historical_weight_source": sha256(ROOT / config["historical_weight_source"]),
            "audit_script": sha256(Path(__file__)),
        },
        "caveat": "All base probabilities are per-row OOF, but base fitting/checkpoint and stat-feature selection are not nested inside this stack audit. This remains development evidence, not an independent validation or LB estimate.",
    }
    output_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
