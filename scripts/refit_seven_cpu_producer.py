#!/usr/bin/env python3
"""Strict full-data CPU refit for the two tabular stack-seven sources.

This is intentionally separate from frozen nested producers.  A root-pinned
config supplies one ``role=full`` job per CPU source: train all canonical
labels, predict only canonical test IDs, and never calibrate on test data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.input_contracts import read_item_ids, require_exact_id_coverage
from src.tabular_pipeline import FeatureCleaner, assemble, cleaned_geometry


CPU_SOURCES = ("stat_current", "convnext_geometry")


def digest(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def validate_hashes(config: dict) -> None:
    for path, expected in config.get("input_sha256", {}).items():
        if digest(path) != expected:
            raise ValueError(f"pinned input changed: {path}")


def validate_full_job(config: dict, job: dict) -> tuple[list[str], list[str]]:
    needed = {"id", "source", "role", "fit_ids", "predict_ids", "fit_ids_sha256", "predict_ids_sha256", "seed", "output_dir", "checkpoint_dir"}
    missing = needed - set(job)
    if missing:
        raise ValueError(f"job missing fields: {sorted(missing)}")
    if job["role"] != "full" or job["source"] not in CPU_SOURCES:
        raise ValueError("only full stat_current/convnext_geometry jobs are supported")
    fit, predict = [str(value) for value in job["fit_ids"]], [str(value) for value in job["predict_ids"]]
    if not fit or not predict or len(fit) != len(set(fit)) or len(predict) != len(set(predict)):
        raise ValueError("fit_ids and predict_ids must be nonempty and unique")
    if set(fit) & set(predict):
        raise ValueError("train/test ID overlap")
    if job["fit_ids_sha256"] != ids_sha256(fit) or job["predict_ids_sha256"] != ids_sha256(predict):
        raise ValueError("job ID checksum mismatch")
    return fit, predict


def source_frame(source: str, recipes: dict, data_root: Path, split: str) -> pd.DataFrame:
    if source == "stat_current":
        frame, _, _ = assemble(data_root, split)
        return cleaned_geometry(frame)
    if source == "convnext_geometry":
        recipe = recipes["sources"][source]
        names = json.loads(Path(recipe["fixed_schema_source"]).read_text())[recipe["fixed_schema_key"]]
        frame = pd.read_csv(data_root / f"{split}_features.csv", dtype={"item_id": str}).set_index("item_id")
        if not frame.index.is_unique or not set(names) <= set(frame.columns):
            raise ValueError(f"convnext geometry schema is not covered by {split}_features")
        return frame.loc[:, names]
    raise ValueError(f"unsupported source: {source}")


def prepare_fit_predict(train_frame: pd.DataFrame, test_frame: pd.DataFrame, fit_ids: list[str], predict_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, FeatureCleaner]:
    if not train_frame.index.is_unique or not test_frame.index.is_unique:
        raise ValueError("feature IDs must be unique")
    require_exact_id_coverage(train_frame.index, fit_ids, name="train feature")
    require_exact_id_coverage(test_frame.index, predict_ids, name="test feature")
    if train_frame.columns.tolist() != test_frame.columns.tolist():
        raise ValueError("train/test feature schema differs; no implicit column creation")
    cleaner = FeatureCleaner().fit(train_frame.loc[fit_ids])
    return cleaner.transform(train_frame.loc[fit_ids]), cleaner.transform(test_frame.loc[predict_ids]), cleaner


def model_for(recipe: dict, seed: int, threads: int) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=int(recipe["iterations"]), depth=int(recipe["depth"]), learning_rate=float(recipe["learning_rate"]),
        loss_function="Logloss", auto_class_weights="SqrtBalanced", random_seed=int(seed),
        l2_leaf_reg=float(recipe["l2_leaf_reg"]), random_strength=float(recipe["random_strength"]),
        bootstrap_type=recipe["bootstrap_type"], subsample=float(recipe["subsample"]), task_type="CPU",
        thread_count=int(threads), verbose=False, allow_writing_files=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    config, job = json.loads(args.config.read_text()), json.loads(args.job.read_text())
    required = {"report", "model_root", "labels", "test_ids", "data_root", "cpu_recipe_file", "expected_train_rows", "expected_test_rows", "input_sha256"}
    if required - set(config):
        raise ValueError(f"config missing fields: {sorted(required - set(config))}")
    validate_hashes(config)
    fit_ids, predict_ids = validate_full_job(config, job)
    if len(fit_ids) != int(config["expected_train_rows"]) or len(predict_ids) != int(config["expected_test_rows"]):
        raise ValueError("job row counts differ from immutable config")
    output, checkpoints = Path(job["output_dir"]), Path(job["checkpoint_dir"])
    if output.exists() or checkpoints.exists():
        raise FileExistsError("output/checkpoint reuse is forbidden for a full refit")
    if not output.resolve().is_relative_to(Path(config["report"]).resolve()):
        raise ValueError("output_dir must be below configured report root")
    if not checkpoints.resolve().is_relative_to(Path(config["model_root"]).resolve()):
        raise ValueError("checkpoint_dir must be below configured model root")
    labels = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id")
    if not labels.index.is_unique:
        raise ValueError("label IDs must be unique")
    require_exact_id_coverage(labels.index, fit_ids, name="canonical labels")
    # Validate the source values before a narrow cast: ``1.5`` must not become
    # an apparently valid positive label merely because ``int8(1.5) == 1``.
    raw_y = labels.loc[fit_ids, TARGET_COLUMNS].apply(pd.to_numeric, errors="raise").to_numpy(np.float64)
    if not np.isfinite(raw_y).all() or not np.isin(raw_y, [0.0, 1.0]).all():
        raise ValueError("labels must be binary")
    y = raw_y.astype(np.int8)
    canonical_test = read_item_ids(config["test_ids"])
    if canonical_test != predict_ids:
        raise ValueError("job predict_ids must exactly preserve authoritative test ID order")
    recipes = json.loads(Path(config["cpu_recipe_file"]).read_text())
    data_root = Path(config["data_root"])
    if Path(recipes["data_root"]).resolve() != data_root.resolve():
        raise ValueError("recipe data root differs from configured data root")
    train_frame = source_frame(job["source"], recipes, data_root, "train")
    test_frame = source_frame(job["source"], recipes, data_root, "test")
    x_fit, x_test, cleaner = prepare_fit_predict(train_frame, test_frame, fit_ids, predict_ids)
    if not np.isfinite(x_fit.replace([np.inf, -np.inf], np.nan).to_numpy(np.float64)).any():
        raise ValueError("no finite fit features")
    output.mkdir(parents=True); checkpoints.mkdir(parents=True)
    started = time.monotonic(); probability = np.empty((len(predict_ids), len(TARGET_COLUMNS)), np.float32); checkpoint_rows = []
    recipe = recipes["sources"][job["source"]]
    for column, target in enumerate(TARGET_COLUMNS):
        model = model_for(recipe["recipe"], int(job["seed"]), int(recipes["common"]["thread_count"]))
        model.fit(x_fit, y[:, column])
        probability[:, column] = model.predict_proba(x_test)[:, 1]
        checkpoint = checkpoints / f"{target.removeprefix('OUTPUT:')}.cbm"
        model.save_model(checkpoint)
        checkpoint_rows.append({"target": target, "path": str(checkpoint), "model_state_sha256": digest(checkpoint)})
    if not np.isfinite(probability).all() or np.any(probability < 0) or np.any(probability > 1):
        raise ValueError("invalid probability tensor")
    np.savez_compressed(output / "predictions.npz", item_id=np.asarray(predict_ids, dtype="U"), probability=probability)
    probability_csv = pd.DataFrame(probability, columns=[f"p_{target}" for target in TARGET_COLUMNS]); probability_csv.insert(0, "item_id", predict_ids); probability_csv.to_csv(output / "probabilities.csv", index=False)
    preprocessing = {"fit_only": True, "scaler": None, "cleaner_columns": cleaner.columns, "cleaner_dropped": cleaner.dropped,
                     "feature_mode": recipe["feature_mode"], "historical_supervised_selection_reused": False}
    (output / "preprocessing.json").write_text(json.dumps(preprocessing, indent=2) + "\n")
    report = {"status": "completed", "job_id": job["id"], "source": job["source"], "role": "full", "seed": int(job["seed"]),
              "target_columns": TARGET_COLUMNS, "fit_rows": len(fit_ids), "predict_rows": len(predict_ids), "fit_id_sha256": ids_sha256(fit_ids), "predict_id_sha256": ids_sha256(predict_ids),
              "recipe": recipe, "preprocessing": preprocessing, "checkpoints": checkpoint_rows, "model_state_hashes": {row["target"]: row["model_state_sha256"] for row in checkpoint_rows},
              "prediction_sha256": digest(output / "predictions.npz"), "probabilities_csv_sha256": digest(output / "probabilities.csv"),
              "preprocessing_sha256": digest(output / "preprocessing.json"), "seconds": time.monotonic() - started,
              "source_sha256": {"runner": digest(__file__), "config": digest(args.config), "job": digest(args.job), "recipes": digest(config["cpu_recipe_file"])},
              "limitations": ["Full-data refit is for test inference after validation selection; it is not a new validation measurement.", "No historical label-selected feature artifact is used."]}
    (output / "fit_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
