#!/usr/bin/env python3
"""No-fit parity audit for legacy versus strict stat-CatBoost input guards."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from scripts.experiment_paths import model_path
from src.config import TARGET_COLUMNS
from src.input_contracts import authoritative_test_ids, require_exact_id_coverage
from src.metrics import enforce_quality_consistency
from src.paths import resolve_data_root
from src.tabular_pipeline import assemble, cleaned_geometry


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def predict(full: Path, columns: list[str], values: np.ndarray) -> np.ndarray:
    output = []
    for target in TARGET_COLUMNS:
        model = CatBoostClassifier()
        model.load_model(full / (target.removeprefix("OUTPUT:") + ".cbm"))
        output.append(model.predict_proba(values)[:, 1])
    return np.stack(output, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/AIC_data"))
    parser.add_argument("--models", default="experiments/tabular/models/models_stat_v1")
    parser.add_argument("--test-ids", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    models = model_path(args.models); full = models / "full_train"
    manifest = json.loads((full / "manifest.json").read_text())
    if not manifest.get("full_refit"):
        raise ValueError("not a full-refit checkpoint")
    columns = json.loads((full / "features.json").read_text())["columns"]
    frame, _, _ = assemble(args.data, "test")
    expected = authoritative_test_ids(args.data, resolve_data_root(args.data), args.test_ids)
    require_exact_id_coverage(frame.index, expected, name="assembled test features")
    cleaned = cleaned_geometry(frame)
    missing = [column for column in columns if column not in cleaned.columns]
    if missing:
        raise ValueError(f"saved checkpoint columns unavailable: {len(missing)}")
    # Historical code's reindex path, versus the strict guarded selection path.
    legacy_x = cleaned.reindex(columns=columns).replace([np.inf, -np.inf], np.nan).astype(float)
    strict_x = cleaned.loc[:, columns].replace([np.inf, -np.inf], np.nan).astype(float)
    matrix_exact = bool(np.array_equal(legacy_x.to_numpy(), strict_x.to_numpy(), equal_nan=True))
    if not matrix_exact:
        raise AssertionError("legacy and strict matrices differ")
    legacy_p = predict(full, columns, legacy_x)
    strict_p = predict(full, columns, strict_x)
    calibration = json.loads((models / "calibration.json").read_text())
    legacy_p = enforce_quality_consistency(legacy_p, calibration["quality_alpha"], calibration["quality_rule"])
    strict_p = enforce_quality_consistency(strict_p, calibration["quality_alpha"], calibration["quality_rule"])
    binary_legacy = legacy_p >= np.asarray(calibration["thresholds"])
    binary_strict = strict_p >= np.asarray(calibration["thresholds"])
    max_abs = float(np.abs(legacy_p - strict_p).max())
    binary_exact = bool(np.array_equal(binary_legacy, binary_strict))
    if max_abs != 0.0 or not binary_exact:
        raise AssertionError(f"saved-model parity failed: max_abs={max_abs}, binary_exact={binary_exact}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix(".npz"), item_id=frame.index.to_numpy(dtype="U"), legacy_probability=legacy_p, strict_probability=strict_p, legacy_binary=binary_legacy, strict_binary=binary_strict)
    report = {
        "status": "PASS", "rows": len(frame), "targets": TARGET_COLUMNS,
        "legacy_matrix_vs_strict_matrix_exact": matrix_exact,
        "probability_max_abs_delta": max_abs, "binary_exact": binary_exact,
        "probability_sha256": {"legacy": digest_array(legacy_p), "strict": digest_array(strict_p)},
        "binary_sha256": {"legacy": digest_array(binary_legacy), "strict": digest_array(binary_strict)},
        "source_sha256": {"audit": sha(Path(__file__)), "predict_stat_current": sha(Path("scripts/predict_stat_features.py")), "legacy_snapshot": sha(Path(__file__).with_name("predict_stat_features_legacy_snapshot.py")), "features": sha(full / "features.json"), "manifest": sha(full / "manifest.json"), "calibration": sha(models / "calibration.json")},
        "note": "No fit, calibration fitting, label read, or GPU work. The legacy reindex and strict loc paths use the same saved full-refit CatBoost checkpoints.",
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
