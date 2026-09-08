#!/usr/bin/env python3
"""Strict CPU producer for nested seven-stack stat/current geometry sources.

The runner receives externally frozen split jobs.  It uses labels only for the
listed fit IDs, never consumes saved OOF probabilities or model weights, and
writes one Nx11 canonical probability matrix for the listed prediction IDs.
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
from src.tabular_pipeline import FeatureCleaner, assemble, cleaned_geometry
from src.nested_seven_contract import CPU_SOURCES, ids_sha256, load_predictions, validate_job, validate_plan


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def id_hash(ids: list[str] | np.ndarray) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def require_job(master: dict, job: dict) -> tuple[list[str], list[str]]:
    needed = {"id", "source", "outer", "inner", "role", "fit_ids", "predict_ids", "seed", "output_dir", "checkpoint_dir"}
    missing = needed - set(job)
    if missing:
        raise ValueError(f"job missing fields: {sorted(missing)}")
    if job["source"] not in master["enabled_sources"]:
        raise ValueError("source is not enabled in master")
    if job["role"] not in {"inner", "dev"}:
        raise ValueError("role must be inner or dev")
    if job["role"] == "inner" and job["inner"] is None:
        raise ValueError("inner role requires inner fold")
    if job["role"] == "dev" and job["inner"] is not None:
        raise ValueError("dev role requires null inner")
    fit = [str(x) for x in job["fit_ids"]]
    pred = [str(x) for x in job["predict_ids"]]
    if not fit or not pred or len(fit) != len(set(fit)) or len(pred) != len(set(pred)):
        raise ValueError("IDs must be nonempty and unique within each role")
    if set(fit) & set(pred):
        raise ValueError("fit_ids and predict_ids overlap")
    return fit, pred


def validate_hashes(master: dict) -> None:
    for raw_path, expected in master.get("input_sha256", {}).items():
        if digest(raw_path) != expected:
            raise ValueError(f"input hash mismatch: {raw_path}")


def label_frame(master: dict, fit_ids: list[str]) -> pd.DataFrame:
    labels = pd.read_csv(master["labels"], dtype={"item_id": str}).set_index("item_id")
    if not labels.index.is_unique:
        raise ValueError("label item_id must be unique")
    if not set(fit_ids) <= set(labels.index):
        raise ValueError("fit IDs are absent from canonical labels")
    # Crucial: callers get only fit labels, never the prediction labels.
    y = labels.loc[fit_ids, TARGET_COLUMNS].astype(np.int8)
    if not np.isin(y.to_numpy(), [0, 1]).all():
        raise ValueError("targets must be binary")
    return y


def source_frame(source: str, recipes: dict, data_root: Path) -> tuple[pd.DataFrame, dict[str, list[str]] | None]:
    if source == "stat_current":
        frame, groups, _ = assemble(data_root, "train")
        frame = cleaned_geometry(frame)
        groups["base_clean"] = groups["base"] + groups["topology"] + ["clean_original_faces_sampled"]
        return frame, groups
    if source == "convnext_geometry":
        recipe = recipes["sources"][source]
        names = json.loads(Path(recipe["fixed_schema_source"]).read_text())[recipe["fixed_schema_key"]]
        frame = pd.read_csv(data_root / "train_features.csv", dtype={"item_id": str}).set_index("item_id")
        if not frame.index.is_unique or not set(names) <= set(frame.columns):
            raise ValueError("convnext geometry schema is not covered by train_features")
        return frame.loc[:, names], None
    raise ValueError(f"unsupported source: {source}")


def prepare_fit_predict(frame: pd.DataFrame, fit_ids: list[str], predict_ids: list[str], columns: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, FeatureCleaner]:
    if columns is not None:
        frame = frame.loc[:, columns]
    if not frame.index.is_unique or not set(fit_ids + predict_ids) <= set(frame.index):
        raise ValueError("feature IDs do not cover frozen job IDs")
    # FeatureCleaner is fit on fit rows only: constant/duplicate determination is
    # independent of all calibration and held labels/features.
    cleaner = FeatureCleaner().fit(frame.loc[fit_ids])
    return cleaner.transform(frame.loc[fit_ids]), cleaner.transform(frame.loc[predict_ids]), cleaner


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
    parser.add_argument("--config", type=Path, required=True, help="root-generated master config")
    parser.add_argument("--job", type=Path, required=True, help="one root-generated split job")
    args = parser.parse_args()
    master = json.loads(args.config.read_text())
    job = json.loads(args.job.read_text())
    required_master = {"report", "splits", "jobs", "gpu_recipe_file", "cpu_recipe_file", "labels", "folds", "model_root"}
    if required_master - set(master):
        raise ValueError(f"master missing: {sorted(required_master - set(master))}")
    plan = json.loads(Path(master["splits"]).read_text())
    validate_plan(plan)
    validate_job(job, plan)
    fit_ids, predict_ids = require_job({"enabled_sources": list(CPU_SOURCES)}, job)
    if job["source"] not in CPU_SOURCES:
        raise ValueError("this CPU runner supports only the two CPU sources")
    recipes_path = Path(master["cpu_recipe_file"])
    recipes = json.loads(recipes_path.read_text())
    if job["source"] not in recipes["sources"]:
        raise ValueError("job source has no CPU recipe")
    validate_hashes(master)
    output, checkpoints = Path(job["output_dir"]), Path(job["checkpoint_dir"])
    report_root, model_root = Path(master["report"]).resolve(), Path(master["model_root"]).resolve()
    if not output.resolve().is_relative_to(report_root):
        raise ValueError("job output_dir must remain below master report root")
    if not checkpoints.resolve().is_relative_to(model_root):
        raise ValueError("job checkpoint_dir must remain below master model_root")
    if output.exists() or checkpoints.exists():
        raise FileExistsError("refusing an existing output/checkpoint directory")
    y = label_frame(master, fit_ids)
    frame, groups = source_frame(job["source"], recipes, Path(recipes["data_root"]))
    # Both sources use the entire declared label-blind raw universe.  The only
    # learned schema operation is FeatureCleaner.fit on fit_ids.
    selected_columns = list(frame.columns)
    selection = {"mode": "none; all declared label-blind raw columns", "historical_supervised_selection_reused": False}
    x_fit, x_pred, cleaner = prepare_fit_predict(frame, fit_ids, predict_ids, selected_columns)
    if not np.isfinite(x_fit.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)).any():
        raise ValueError("no finite fit features")
    output.mkdir(parents=True); checkpoints.mkdir(parents=True)
    probabilities = np.zeros((len(predict_ids), len(TARGET_COLUMNS)), dtype=np.float32)
    checkpoint_rows = []
    started = time.monotonic()
    recipe = recipes["sources"][job["source"]]
    for target_index, target in enumerate(TARGET_COLUMNS):
        model = model_for(recipe["recipe"], int(job["seed"]), int(recipes["common"]["thread_count"]))
        model.fit(x_fit, y.iloc[:, target_index])
        probabilities[:, target_index] = model.predict_proba(x_pred)[:, 1]
        checkpoint = checkpoints / f"{target.removeprefix('OUTPUT:')}.cbm"
        model.save_model(checkpoint)
        checkpoint_rows.append({"target": target, "path": str(checkpoint), "model_state_sha256": digest(checkpoint)})
    if probabilities.shape != (len(predict_ids), 11) or not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("invalid probability tensor")
    np.savez_compressed(output / "predictions.npz", item_id=np.asarray(predict_ids, dtype="U"), probability=probabilities)
    report = {
        "status": "completed", "job_id": job["id"], "source": job["source"], "outer": job["outer"], "inner": job["inner"], "role": job["role"], "output_dir": str(output), "checkpoint_dir": str(checkpoints),
        "seed": int(job["seed"]), "target_columns": TARGET_COLUMNS, "fit_rows": len(fit_ids), "predict_rows": len(predict_ids),
        "fit_id_sha256": ids_sha256(fit_ids), "predict_id_sha256": ids_sha256(predict_ids), "recipe": recipe,
        "preprocessing": {"fit_only": True, "cleaner_columns": cleaner.columns, "cleaner_dropped": cleaner.dropped}, "selection": selection,
        "checkpoints": checkpoint_rows, "model_state_hashes": {row["target"]: row["model_state_sha256"] for row in checkpoint_rows}, "prediction_sha256": digest(output / "predictions.npz"), "seconds": time.monotonic() - started,
        "source_sha256": {"runner": digest(__file__), "master_config": digest(args.config), "job": digest(args.job), "recipes": digest(recipes_path), "splits": digest(master["splits"])},
        "limitations": ["This CPU reconstruction uses strict fit-only feature cleaning.", "Both sources use all declared label-blind raw columns and fit-only FeatureCleaner; no historical label-selected feature artifact is loaded."],
    }
    (output / "fit_report.json").write_text(json.dumps(report, indent=2) + "\n")

if __name__ == "__main__":
    main()
