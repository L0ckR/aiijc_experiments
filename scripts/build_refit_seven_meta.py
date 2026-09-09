"""Fit the frozen seven-source meta model and its cross-fitted calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.nested_seven_contract import SOURCES


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def logits(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def load_source_package(path, ids_key, keys, expected_ids):
    if list(keys) != list(SOURCES):
        raise ValueError("source keys/order differ from nested validation")
    with np.load(path, allow_pickle=False) as z:
        ids = z[ids_key].astype(str).tolist()
        values = np.stack([np.asarray(z[key], dtype=np.float64) for key in keys], axis=2)
    if ids != expected_ids or values.shape != (len(ids), 11, 7):
        raise ValueError("source IDs/order/shape mismatch")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("source probabilities must be finite in [0,1]")
    return values


def fit_meta(x, y, seed):
    models = []
    for j in range(11):
        if np.unique(y[:, j]).size < 2:
            models.append(float(y[0, j]))
        else:
            model = LogisticRegression(C=.1, max_iter=2000, solver="lbfgs", class_weight=None,
                                       random_state=seed)
            model.fit(logits(x[:, j, :]), y[:, j])
            models.append(model)
    return models


def predict_meta(models, x):
    return np.column_stack([
        np.full(len(x), model, dtype=np.float64) if isinstance(model, float)
        else model.predict_proba(logits(x[:, j, :]))[:, 1]
        for j, model in enumerate(models)
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg.get("sources") != list(SOURCES):
        raise ValueError("source order differs from nested validation")
    out = Path(cfg["output_dir"])
    if out.exists():
        raise FileExistsError(out)
    for path, digest in cfg["input_sha256"].items():
        if sha256(path) != digest:
            raise ValueError("pinned input changed: " + path)

    frame = pd.read_csv(cfg["labels"], dtype={"item_id": str})
    if frame.item_id.duplicated().any():
        raise ValueError("duplicate training ID")
    ids = frame.item_id.tolist()
    raw_y = frame[TARGET_COLUMNS].to_numpy()
    if raw_y.shape != (len(ids), 11) or not np.isin(raw_y, [0, 1]).all():
        raise ValueError("labels must be binary with canonical 11-column order")
    y = raw_y.astype(np.int8)
    folds_frame = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")
    folds = folds_frame.loc[ids, cfg["fold_column"]].to_numpy(int)
    if set(folds.tolist()) != {0, 1, 2}:
        raise ValueError("exact original three folds required")
    oof_spec = cfg["oof_package"]
    oof = load_source_package(oof_spec["path"], oof_spec["ids_key"], oof_spec["source_keys"], ids)

    crossfit = np.full((len(ids), 11), np.nan, dtype=np.float64)
    fold_models = {}
    for fold in range(3):
        train, held = folds != fold, folds == fold
        models = fit_meta(oof[train], y[train], cfg["meta_seed"] + fold)
        crossfit[held] = predict_meta(models, oof[held])
        fold_models[str(fold)] = models
    if not np.isfinite(crossfit).all():
        raise ValueError("incomplete cross-fitted meta predictions")
    recipe = fit_block_calibration_v2(y, crossfit, crossfit[:, :10])
    crossfit_binary = apply_block_calibration_v2(crossfit, crossfit[:, :10], recipe)
    final_models = fit_meta(oof, y, cfg["meta_seed"])

    out.mkdir(parents=True)
    joblib.dump({"schema": "stack7_same_label_meta_v1", "sources": list(SOURCES),
                 "models": final_models, "crossfit_models": fold_models,
                 "meta_recipe": cfg["meta_recipe"], "calibration": recipe,
                 "training_ids": ids, "folds": folds.tolist()}, out / "meta.joblib")
    np.savez_compressed(out / "predictions.npz", item_id=np.asarray(ids, dtype=str), outer_fold=folds,
                        crossfit_raw=crossfit, crossfit_binary=crossfit_binary)
    result = {"status": "completed", "rows": len(ids),
              "sources": list(SOURCES), "calibration": recipe,
              "calibration_role": "all-row cross-fitted meta predictions; deployment calibration, not an independent score",
              "meta_fit_role": "final same-label LR fit on all base OOF rows",
              "config_sha256": sha256(args.config), "runner_sha256": sha256(__file__),
              "meta_sha256": sha256(out / "meta.joblib"), "predictions_sha256": sha256(out / "predictions.npz")}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
