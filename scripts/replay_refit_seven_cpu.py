#!/usr/bin/env python3
"""Label-free exact replay gate for a saved full stack-seven CPU refit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from refit_seven_cpu_producer import CPU_SOURCES, digest, ids_sha256, source_frame, validate_full_job, validate_hashes
from src.config import TARGET_COLUMNS
from src.input_contracts import read_item_ids


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True); parser.add_argument("--job", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("refusing to overwrite replay evidence")
    config, job = json.loads(args.config.read_text()), json.loads(args.job.read_text())
    validate_hashes(config); fit_ids, predict_ids = validate_full_job(config, job)
    if len(fit_ids) != int(config["expected_train_rows"]) or len(predict_ids) != int(config["expected_test_rows"]):
        raise ValueError("job row counts differ from immutable config")
    if job["source"] not in CPU_SOURCES or read_item_ids(config["test_ids"]) != predict_ids:
        raise ValueError("source or authoritative test IDs mismatch")
    report_path, prediction_path = Path(job["output_dir"]) / "fit_report.json", Path(job["output_dir"]) / "predictions.npz"
    report = json.loads(report_path.read_text())
    required = {"job_id", "source", "role", "seed", "target_columns", "fit_rows", "predict_rows", "fit_id_sha256", "predict_id_sha256", "recipe", "preprocessing", "checkpoints", "model_state_hashes", "prediction_sha256", "probabilities_csv_sha256", "preprocessing_sha256", "source_sha256"}
    if required - set(report):
        raise ValueError(f"saved report misses provenance fields: {sorted(required - set(report))}")
    if (report.get("job_id") != job["id"] or report.get("source") != job["source"] or report.get("role") != "full"
            or report.get("seed") != int(job["seed"]) or report.get("target_columns") != TARGET_COLUMNS
            or report.get("fit_rows") != len(fit_ids) or report.get("predict_rows") != len(predict_ids)
            or report.get("fit_id_sha256") != ids_sha256(fit_ids) or report.get("predict_id_sha256") != ids_sha256(predict_ids)):
        raise ValueError("saved report/job ID mismatch")
    expected_source = {"runner": digest(Path(__file__).with_name("refit_seven_cpu_producer.py")), "config": digest(args.config),
                       "job": digest(args.job), "recipes": digest(config["cpu_recipe_file"])}
    if report["source_sha256"] != expected_source:
        raise ValueError("saved report source lineage differs from pinned runner/config/job/recipe")
    if report["prediction_sha256"] != digest(prediction_path) or report["probabilities_csv_sha256"] != digest(Path(job["output_dir"]) / "probabilities.csv") or report["preprocessing_sha256"] != digest(Path(job["output_dir"]) / "preprocessing.json"):
        raise ValueError("saved output lineage hash mismatch")
    with np.load(prediction_path, allow_pickle=False) as saved:
        ids, probability = saved["item_id"].astype(str).tolist(), saved["probability"]
    if ids != predict_ids or probability.shape != (len(predict_ids), len(TARGET_COLUMNS)):
        raise ValueError("saved predictions have wrong IDs or shape")
    recipes = json.loads(Path(config["cpu_recipe_file"]).read_text()); data_root = Path(config["data_root"])
    if report["recipe"] != recipes["sources"][job["source"]]:
        raise ValueError("saved recipe differs from pinned recipe")
    train_frame = source_frame(job["source"], recipes, data_root, "train"); test_frame = source_frame(job["source"], recipes, data_root, "test")
    # Reuse only saved feature columns; no labels enter this replay.
    columns = report["preprocessing"]["cleaner_columns"]
    if train_frame.columns.tolist() != test_frame.columns.tolist() or not set(columns) <= set(train_frame.columns):
        raise ValueError("saved preprocessing schema is unavailable")
    x_test = test_frame.loc[predict_ids, columns].replace([np.inf, -np.inf], np.nan).astype(float)
    replay = np.empty_like(probability); hashes = {}
    for column, target in enumerate(TARGET_COLUMNS):
        row = next((entry for entry in report["checkpoints"] if entry["target"] == target), None)
        if row is None or digest(row["path"]) != row["model_state_sha256"]:
            raise ValueError("checkpoint missing or hash mismatch")
        model = CatBoostClassifier(); model.load_model(row["path"]); replay[:, column] = model.predict_proba(x_test)[:, 1]; hashes[target] = row["model_state_sha256"]
    if hashes != report["model_state_hashes"]:
        raise ValueError("checkpoint lineage disagrees with report summary")
    if not np.isfinite(replay).all() or np.any(replay < 0) or np.any(replay > 1):
        raise ValueError("invalid replay probabilities")
    delta = float(np.abs(replay - probability).max())
    if delta > 1e-12:
        raise AssertionError(f"saved model replay differs: {delta}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"status": "PASS", "label_free": True, "job_id": job["id"], "source": job["source"], "rows": len(predict_ids), "max_abs_delta": delta,
                                       "prediction_sha256": digest(prediction_path), "fit_report_sha256": digest(report_path), "model_state_hashes": hashes,
                                       "source_sha256": {"replayer": digest(__file__), "config": digest(args.config), "job": digest(args.job), "runner": digest(Path(__file__).with_name("refit_seven_cpu_producer.py"))}}, indent=2) + "\n")


if __name__ == "__main__":
    main()
