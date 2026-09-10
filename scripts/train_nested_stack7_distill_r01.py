"""Outer-fold Stack7-teacher distillation into one SigLIP FrozenViewHeadV2 student.

Teacher soft targets are reconstructed only from nested inner OOF producer outputs
and their matching outer Stack7 meta state.  The output remains one student model.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score

from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.metrics import competition_score, enforce_quality_consistency
from src.nested_seven_contract import CPU_SOURCES, SOURCES, ids_sha256, load_predictions, validate_job, validate_plan
from src.tabular_pipeline import FeatureCleaner, assemble, cleaned_geometry

ARMS = ("hard", "stack7_kd")


def sha(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_ids(path: str | Path) -> list[str]:
    ids = pd.read_csv(path, dtype={"item_id": str}, usecols=["item_id"])["item_id"].astype(str).tolist()
    if not ids or len(ids) != len(set(ids)) or any(not x for x in ids):
        raise ValueError(f"invalid canonical IDs: {path}")
    return ids


def read_labels(path: str | Path, ids: list[str]) -> np.ndarray:
    table = pd.read_csv(path, dtype={"item_id": str}, usecols=["item_id", *TARGET_COLUMNS]).set_index("item_id")
    if table.index.duplicated().any() or set(ids) - set(table.index):
        raise ValueError("label coverage")
    raw = table.loc[ids, TARGET_COLUMNS].to_numpy()
    if raw.shape != (len(ids), len(TARGET_COLUMNS)) or not np.isin(raw, [0, 1]).all():
        raise ValueError("labels must be binary before cast")
    return raw.astype(np.int8)


def cache_rows(cache: str | Path, ids_path: str | Path, wanted: list[str]) -> np.ndarray:
    source_ids = load_ids(ids_path)
    loc = pd.Index(source_ids).get_indexer(wanted)
    if (loc < 0).any():
        raise ValueError("SigLIP cache lacks requested IDs")
    value = np.asarray(np.load(cache, mmap_mode="r")[loc], dtype=np.float32)
    if value.shape != (len(wanted), 6, 2304) or not np.isfinite(value).all():
        raise ValueError("invalid raw six-view SigLIP cache")
    return value


def prepare_geometry(data_root: str | Path, fit_ids: list[str], predict_ids: list[str]) -> tuple[np.ndarray, dict]:
    ids = fit_ids + predict_ids
    if len(ids) != len(set(ids)):
        raise ValueError("geometry IDs overlap")
    frame, _, _ = assemble(Path(data_root), "train")
    frame = cleaned_geometry(frame).loc[ids]
    cleaner = FeatureCleaner().fit(frame.iloc[:len(fit_ids)])
    transformed = cleaner.transform(frame)
    median = transformed.iloc[:len(fit_ids)].median().fillna(0.0)
    filled = transformed.fillna(median).astype(np.float32)
    mean = filled.iloc[:len(fit_ids)].mean().to_numpy(np.float32)
    std = filled.iloc[:len(fit_ids)].std(ddof=0).to_numpy(np.float32).clip(1e-6)
    values = np.clip((filled.to_numpy(np.float32) - mean) / std, -10.0, 10.0)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite geometry")
    state = {
        "columns": list(cleaner.columns), "median": median.to_numpy(np.float32), "mean": mean, "std": std,
        "dropped": cleaner.dropped, "fit_ids_sha256": ids_sha256(fit_ids), "kind": "all_cleaned_fit_only",
    }
    return values.astype(np.float32), state


def fixed_orders(seed: int, rows: int, epochs: int) -> list[np.ndarray]:
    generator = torch.Generator().manual_seed(seed)
    return [torch.randperm(rows, generator=generator).numpy().astype(np.int32) for _ in range(epochs)]


def teacher_target_at_temperature(teacher_probability: np.ndarray, temperature: float) -> np.ndarray:
    """Independent Bernoulli teacher target sigmoid(logit(p_teacher)/T)."""
    if temperature <= 0:
        raise ValueError("positive temperature required")
    p = np.asarray(teacher_probability, dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("invalid teacher probability")
    logits = np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
    target = 1 / (1 + np.exp(-(logits / temperature)))
    if not np.isfinite(target).all() or (target < 0).any() or (target > 1).any():
        raise ValueError("invalid temperature-scaled teacher target")
    return target.astype(np.float32)


def soft_bernoulli_cross_entropy(logits: torch.Tensor, teacher_target: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("positive temperature required")
    if teacher_target.shape != logits.shape or not torch.isfinite(teacher_target).all() or (teacher_target < 0).any() or (teacher_target > 1).any():
        raise ValueError("invalid temperature-scaled teacher target")
    return torch.nn.functional.binary_cross_entropy_with_logits(logits / temperature, teacher_target)


def mixed_kd_loss(logits: torch.Tensor, hard_target: torch.Tensor, teacher_probability: torch.Tensor, hard_bce, temperature: float, hard_weight: float, soft_weight: float) -> torch.Tensor:
    if hard_weight < 0 or soft_weight < 0 or hard_weight + soft_weight <= 0:
        raise ValueError("invalid loss weights")
    hard = hard_bce(logits, hard_target)
    soft = soft_bernoulli_cross_entropy(logits, teacher_probability, temperature)
    return hard_weight * hard + soft_weight * temperature * temperature * soft


def loss_for_arm(logits: torch.Tensor, hard_target: torch.Tensor, teacher_probability: torch.Tensor, hard_bce, arm: str, temperature: float) -> torch.Tensor:
    if arm == "hard":
        return mixed_kd_loss(logits, hard_target, teacher_probability, hard_bce, temperature, 1.0, 0.0)
    if arm == "stack7_kd":
        return mixed_kd_loss(logits, hard_target, teacher_probability, hard_bce, temperature, 0.5, 0.5)
    raise ValueError("unknown arm")


def predict(model: FrozenViewHeadV2, views: np.ndarray, geometry: np.ndarray, batch_size: int) -> np.ndarray:
    if len(views) != len(geometry):
        raise ValueError("prediction rows")
    out = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(views), batch_size):
            # materialize each advanced-index batch as the historical CPU path does
            v = torch.from_numpy(np.array(views[start:start + batch_size], dtype=np.float32, copy=True))
            g = torch.from_numpy(np.array(geometry[start:start + batch_size], dtype=np.float32, copy=True))
            out.append(torch.sigmoid(model(v, g)).numpy())
    value = np.concatenate(out).astype(np.float64)
    if value.shape != (len(views), 11) or not np.isfinite(value).all() or (value < 0).any() or (value > 1).any():
        raise ValueError("invalid prediction")
    return value


def manual_meta_probability(model, oof: np.ndarray) -> np.ndarray:
    clipped = np.clip(oof, 1e-5, 1 - 1e-5)
    logits = np.log(clipped / (1 - clipped))
    columns = []
    for target, fitted in enumerate(model["models"]):
        if isinstance(fitted, float):
            columns.append(np.full(len(oof), fitted, dtype=np.float64))
        else:
            score = logits[:, target, :] @ fitted.coef_[0] + fitted.intercept_[0]
            columns.append(1 / (1 + np.exp(-score)))
    value = np.column_stack(columns)
    if value.shape != (len(oof), 11) or not np.isfinite(value).all() or (value < 0).any() or (value > 1).any():
        raise ValueError("invalid manually reconstructed teacher")
    return value


def validate_teacher_inner_job(job: dict, plan: dict, outer: dict, inner: dict, source: str) -> None:
    cal, held = set(outer["cal_ids"]), set(outer["held_ids"])
    validate_job(job, plan)
    expected = f"o{outer['outer']}_i{inner['inner']}_{source}"
    if job["id"] != expected or job["outer"] != outer["outer"] or job["role"] != "inner" or job["inner"] != inner["inner"] or job["source"] != source:
        raise ValueError("teacher job identity")
    if set(job["fit_ids"]) & (cal | held) or set(job["predict_ids"]) & (cal | held):
        raise ValueError("teacher inner producer crosses outer cal/held")
    if job["fit_ids"] != inner["fit_ids"] or job["predict_ids"] != inner["val_ids"]:
        raise ValueError("teacher inner producer split mismatch")


def validate_teacher_report(report: dict, job: dict, entry: dict, source: str, number: int, inner_number: int) -> None:
    """Validate the explicit GPU or legacy-CPU producer-report schema without fallthrough."""
    job_id = job["id"]
    if source in CPU_SOURCES:
        valid = (report.get("status") == "completed" and report.get("job_id") == job_id and report.get("source") == source and report.get("outer") == number and report.get("inner") == inner_number and report.get("role") == "inner" and report.get("fit_rows") == len(job["fit_ids"]) and report.get("predict_rows") == len(job["predict_ids"]) and report.get("fit_id_sha256") == ids_sha256(job["fit_ids"]) and report.get("predict_id_sha256") == ids_sha256(job["predict_ids"]) and report.get("prediction_sha256") == entry["predictions_sha256"] and report.get("target_columns") == list(TARGET_COLUMNS) and report.get("source_sha256", {}).get("job") == entry["job_sha256"])
    else:
        valid = (report.get("status") == "completed" and report.get("job_id") == job_id and report.get("source") == source and report.get("training_ids") == job["fit_ids"] and report.get("predict_ids") == job["predict_ids"] and report.get("train_ids_sha256") == ids_sha256(job["fit_ids"]) and report.get("predict_ids_sha256") == ids_sha256(job["predict_ids"]) and report.get("predictions_sha256") == entry["predictions_sha256"] and report.get("columns") == list(TARGET_COLUMNS) and report.get("held_labels_used") is False and report.get("job_sha256") == entry["job_sha256"])
    if not valid:
        raise ValueError("teacher report lineage")


def build_teacher_for_outer(cfg: dict, plan: dict, outer: dict, job_entries: dict, job_index_hashes: dict, meta_state_hashes: dict, producer_report_hashes: dict) -> tuple[np.ndarray, dict]:
    number = int(outer["outer"])
    dev, cal, held = [list(map(str, outer[key])) for key in ("dev_ids", "cal_ids", "held_ids")]
    dev_loc = {item: pos for pos, item in enumerate(dev)}
    oof = np.full((len(dev), 11, len(SOURCES)), np.nan, dtype=np.float64)
    producer_records = []
    for source_pos, source in enumerate(SOURCES):
        for inner in outer["inner_splits"]:
            job_id = f"o{number}_i{inner['inner']}_{source}"
            entry = job_entries.get(job_id)
            if entry is None:
                raise ValueError("missing pinned producer job " + job_id)
            job_path = Path(entry["job"])
            report_path = Path(entry["report"])
            prediction_path = Path(entry["predictions"])
            for path, expected in ((job_path, entry["job_sha256"]), (report_path, entry["report_sha256"]), (prediction_path, entry["predictions_sha256"])):
                if sha(path) != expected:
                    raise ValueError("changed teacher producer input: " + str(path))
            if job_index_hashes.get(str(job_path)) != entry["job_sha256"]:
                raise ValueError("teacher job differs from frozen nested index")
            job = json.loads(job_path.read_text())
            validate_teacher_inner_job(job, plan, outer, inner, source)
            report = json.loads(report_path.read_text())
            validate_teacher_report(report, job, entry, source, number, inner["inner"])
            if producer_report_hashes.get(job_id) != entry["report_sha256"]:
                raise ValueError("teacher report differs from nested results")
            value = load_predictions(prediction_path, inner["val_ids"])
            oof[[dev_loc[item] for item in inner["val_ids"]], :, source_pos] = value
            producer_records.append({"id": job_id, "job": str(job_path), "job_sha256": entry["job_sha256"], "report": str(report_path), "report_sha256": entry["report_sha256"], "predictions": str(prediction_path), "predictions_sha256": entry["predictions_sha256"], "fit_ids_sha256": ids_sha256(job["fit_ids"]), "predict_ids_sha256": ids_sha256(job["predict_ids"])})
    if not np.isfinite(oof).all():
        raise ValueError("incomplete dev teacher OOF")
    meta_path = Path(cfg["meta_models"][str(number)])
    expected_meta = cfg["meta_model_sha256"][str(number)]
    if sha(meta_path) != expected_meta or meta_state_hashes.get(meta_path.name) != expected_meta:
        raise ValueError("Stack7 meta state hash mismatch")
    meta = joblib.load(meta_path)
    if list(meta.get("sources", [])) != list(SOURCES) or meta.get("fit_ids") != dev or meta.get("fit_ids_sha256") != ids_sha256(dev):
        raise ValueError("Stack7 meta dev provenance")
    if meta.get("cal_ids") != cal or meta.get("held_ids") != held:
        raise ValueError("Stack7 meta outer partition provenance")
    teacher = manual_meta_probability(meta, oof)
    sklearn_value = np.column_stack([
        np.full(len(oof), fitted, dtype=np.float64) if isinstance(fitted, float) else fitted.predict_proba(np.log(np.clip(oof[:, target, :], 1e-5, 1-1e-5) / (1-np.clip(oof[:, target, :], 1e-5, 1-1e-5))))[:, 1]
        for target, fitted in enumerate(meta["models"])
    ])
    delta = float(np.abs(teacher - sklearn_value).max())
    if delta > 1e-14:
        raise AssertionError("manual Stack7 coefficient reconstruction mismatch")
    record = {"outer": number, "dev_ids_sha256": ids_sha256(dev), "cal_ids_sha256": ids_sha256(cal), "held_ids_sha256": ids_sha256(held), "oof_shape": list(oof.shape), "meta_path": str(meta_path), "meta_sha256": expected_meta, "meta_in_sample_on_dev": True, "manual_vs_sklearn_max_abs": delta, "producers": producer_records}
    return teacher, record


def validate_config(cfg: dict, config_path: Path) -> None:
    expected = {"epochs": 40, "batch_size": 64, "learning_rate": 0.0005, "weight_decay": 0.01, "threads": 4, "interop_threads": 1, "width": 256, "seeds": [42, 43], "arms": list(ARMS), "temperature": 2.0, "hard_weight": 0.5, "soft_weight": 0.5, "gradient_clip": 5.0}
    if cfg.get("recipe") != expected or cfg.get("config_path") != str(config_path):
        raise ValueError("fixed recipe/config path")
    required = {"scripts/train_nested_stack7_distill_r01.py", "src/frozen_view_head_v2.py", "src/frozen_view_head.py", "src/tabular_pipeline.py", "src/block_calibration_v2.py", "src/calibration_thresholds.py", "src/metrics.py", "src/config.py", "src/nested_seven_contract.py", cfg["labels"], cfg["siglip_cache"], cfg["siglip_ids"], "data/siglip2_so400m384/config.json", "data/siglip2_so400m384/train_complete.json", cfg["data_root"] + "/train_features.csv", cfg["data_root"] + "/train_topology.csv", cfg["data_root"] + "/train_stat_v1.csv", cfg["splits"], cfg["jobs_index"], cfg["nested_results"]}
    if set(cfg.get("input_sha256", {})) != required:
        raise ValueError("required static pin set differs")
    for path, digest in cfg["input_sha256"].items():
        if sha(path) != digest:
            raise ValueError("changed static pin " + path)


def recheck_pins(cfg: dict, config_path: Path, config_sha_start: str) -> None:
    if sha(config_path) != config_sha_start:
        raise ValueError("configuration changed during staged execution")
    validate_config(cfg, config_path)


def metrics(y: np.ndarray, raw: np.ndarray, binary: np.ndarray, recipe: dict | None = None, reconciled: np.ndarray | None = None) -> dict:
    recon = reconciled if reconciled is not None else enforce_quality_consistency(raw, recipe["quality"]["alpha"], recipe["quality"]["rule"])
    if recon.shape != raw.shape or not np.isfinite(recon).all():
        raise ValueError("invalid reconciled probability")
    return {"score": competition_score(y, binary), "raw_ap": average_precision_score(y, raw, average=None).tolist(), "reconciled_ap": average_precision_score(y, recon, average=None).tolist(), "f1": f1_score(y, binary, average=None, zero_division=0).tolist(), "tp": ((y == 1) & (binary == 1)).sum(0).astype(int).tolist(), "fp": ((y == 0) & (binary == 1)).sum(0).astype(int).tolist(), "fn": ((y == 1) & (binary == 0)).sum(0).astype(int).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    validate_config(cfg, args.config)
    config_sha_start = sha(args.config)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out, models = Path(cfg["output"]), Path(cfg["models"])
    if out.exists() or models.exists():
        raise FileExistsError("fresh output/model paths required")
    plan = json.loads(Path(cfg["splits"]).read_text())
    validate_plan(plan)
    all_ids = load_ids(cfg["labels"])
    if len(all_ids) != 8964 or all_ids != plan["item_ids"]:
        raise ValueError("canonical IDs/split plan")
    job_entries_list = json.loads(Path(cfg["jobs_index"]).read_text())
    job_index_hashes = {entry["path"]: entry["sha256"] for entry in job_entries_list}
    job_entries = {entry["id"]: entry for entry in cfg["teacher_producers"]}
    if len(job_entries) != 63 or len(job_entries_list) != 84 or len(job_index_hashes) != 84:
        raise ValueError("teacher producer index cardinality")
    nested_results = json.loads(Path(cfg["nested_results"]).read_text())
    meta_state_hashes = nested_results.get("meta_state_sha256", {})
    producer_report_hashes = nested_results.get("producer_report_sha256", {})
    views = cache_rows(cfg["siglip_cache"], cfg["siglip_ids"], all_ids)
    id_loc = {item: idx for idx, item in enumerate(all_ids)}
    out.mkdir(parents=True)
    models.mkdir(parents=True)
    started = time.monotonic()
    # Before any label read or student fit: produce, pin, and independently replay every dev-only teacher.
    teacher_records, teacher_arrays = [], {}
    for outer in plan["outer_splits"]:
        teacher, record = build_teacher_for_outer(cfg, plan, outer, job_entries, job_index_hashes, meta_state_hashes, producer_report_hashes)
        teacher_arrays[f"o{outer['outer']}_item_id"] = np.asarray(outer["dev_ids"], dtype="U36")
        teacher_arrays[f"o{outer['outer']}_teacher_probability"] = teacher
        teacher_arrays[f"o{outer['outer']}_teacher_target_t2"] = teacher_target_at_temperature(teacher, 2.0)
        teacher_records.append(record)
    teacher_path = out / "teacher_inputs_before_labels.npz"
    np.savez_compressed(teacher_path, **teacher_arrays)
    teacher_manifest = {"status": "completed", "stage": "teacher_before_any_student_label", "teacher_inputs_sha256": sha(teacher_path), "config_sha256": sha(args.config), "records": teacher_records, "note": "Teacher meta is in-sample on outer dev; no outer cal/held teacher loss.", "loss_target": "sigmoid(logit(teacher_probability)/2.0)"}
    write_json(out / "teacher_inputs_manifest.json", teacher_manifest)
    # Stage 1: each student's hard targets are its outer dev labels only.
    raw, run_records = {"item_id": np.asarray(all_ids, dtype="U36")}, []
    for outer in plan["outer_splits"]:
        number = int(outer["outer"])
        dev, cal, held = [list(map(str, outer[key])) for key in ("dev_ids", "cal_ids", "held_ids")]
        ydev = read_labels(cfg["labels"], dev)
        teacher = teacher_arrays[f"o{number}_teacher_target_t2"]
        if teacher.shape != ydev.shape:
            raise ValueError("temperature-scaled teacher/train label shape")
        g, scaler = prepare_geometry(cfg["data_root"], dev, cal + held)
        loc = np.asarray([id_loc[item] for item in dev + cal + held])
        v = views[loc]
        vdev, vcalheld = v[:len(dev)], v[len(dev):]
        gdev, gcalheld = g[:len(dev)], g[len(dev):]
        raw[f"o{number}_item_id"] = np.asarray(cal + held, dtype="U36")
        pos = torch.from_numpy(np.sqrt((len(ydev) - ydev.sum(0)) / np.maximum(ydev.sum(0), 1)).clip(.75, 6).astype(np.float32))
        hard_bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos)
        for seed in cfg["recipe"]["seeds"]:
            torch.manual_seed(seed); np.random.seed(seed)
            prototype = FrozenViewHeadV2(2304, g.shape[1], targets=11, width=256)
            initial = copy.deepcopy(prototype.state_dict())
            initial_path = models / f"o{number}_initial_seed{seed}.pt"
            torch.save(initial, initial_path)
            orders = fixed_orders(seed, len(dev), cfg["recipe"]["epochs"])
            order_path = out / f"o{number}_seed{seed}_orders.npz"
            np.savez_compressed(order_path, **{f"epoch{i+1}": order for i, order in enumerate(orders)})
            for arm in ARMS:
                torch.manual_seed(seed); np.random.seed(seed)
                model = FrozenViewHeadV2(2304, g.shape[1], targets=11, width=256)
                model.load_state_dict(initial, strict=True)
                fit_started = time.monotonic()
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)
                losses, updates = [], 0
                for epoch, order in enumerate(orders, 1):
                    model.train(); epoch_losses = []
                    for start in range(0, len(order), 64):
                        take = order[start:start + 64]
                        logits = model(torch.from_numpy(vdev[take]), torch.from_numpy(gdev[take]))
                        loss = loss_for_arm(logits, torch.from_numpy(ydev[take]).float(), torch.from_numpy(teacher[take]), hard_bce, arm, 2.0)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("nonfinite student loss")
                        optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True); optimizer.step()
                        updates += 1; epoch_losses.append(float(loss.detach()))
                    scheduler.step(); losses.append(float(np.mean(epoch_losses)))
                    if epoch % 5 == 0:
                        progress = {"pid": os.getpid(), "outer": number, "seed": seed, "arm": arm, "epoch": epoch, "loss": losses[-1], "successful_updates": updates, "elapsed_seconds": time.monotonic() - started, "label_stage": "dev_only"}
                        write_json(out / "progress.json", progress); print(json.dumps(progress), flush=True)
                expected_updates = sum((len(dev) + 63) // 64 for _ in range(40))
                if updates != expected_updates:
                    raise AssertionError("unexpected optimizer update count")
                checkpoint = models / f"o{number}_{arm}_seed{seed}.pt"
                checkpoint_payload = {"model": model.state_dict(), "outer": number, "seed": seed, "arm": arm, "epochs": 40, "updates": updates, "training_ids": dev, "calibration_ids": cal, "held_ids": held, "training_ids_sha256": ids_sha256(dev), "calibration_ids_sha256": ids_sha256(cal), "held_ids_sha256": ids_sha256(held), "geometry_preprocessing": scaler, "geometry_fit_ids_sha256": scaler["fit_ids_sha256"], "teacher_inputs_sha256": sha(teacher_path), "teacher_meta_in_sample_on_dev": True, "initial_sha256": sha(initial_path), "orders_sha256": sha(order_path), "config_sha256": sha(args.config)}
                torch.save(checkpoint_payload, checkpoint)
                raw_value = predict(model, vcalheld, gcalheld, 64)
                reload = FrozenViewHeadV2(2304, g.shape[1], targets=11, width=256)
                loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
                reload.load_state_dict(loaded["model"], strict=True)
                replay = predict(reload, vcalheld, gcalheld, 64)
                maximum = float(np.abs(raw_value - replay).max())
                if maximum != 0.0:
                    raise AssertionError("checkpoint raw replay mismatch")
                key = f"o{number}_{arm}_seed{seed}"
                raw[key + "_raw"] = raw_value
                run_records.append({"outer": number, "seed": seed, "arm": arm, "checkpoint": str(checkpoint), "checkpoint_sha256": sha(checkpoint), "training_ids_sha256": ids_sha256(dev), "calibration_ids_sha256": ids_sha256(cal), "held_ids_sha256": ids_sha256(held), "geometry_fit_ids_sha256": scaler["fit_ids_sha256"], "initial_sha256": sha(initial_path), "orders_sha256": sha(order_path), "updates": updates, "cpu_replay_max_abs": maximum, "training_seconds": time.monotonic() - fit_started, "loss_history": losses})
    raw_path = out / "raw_all_twelve_before_calibration_labels.npz"
    np.savez_compressed(raw_path, **raw)
    runs_path = out / "training_runs_before_calibration.json"
    write_json(runs_path, run_records)
    raw_sha_start, runs_sha_start = sha(raw_path), sha(runs_path)
    write_json(out / "raw_complete_before_calibration_labels.json", {"status": "completed", "raw_sha256": raw_sha_start, "training_runs_sha256": runs_sha_start, "teacher_manifest_sha256": sha(out / "teacher_inputs_manifest.json"), "config_sha256": sha(args.config), "runs": len(run_records)})
    # Stage 2: cal labels only after all twelve checkpoint/raw replays are frozen.
    recheck_pins(cfg, args.config, config_sha_start)
    frozen, recipes = {"item_id": raw["item_id"]}, []
    for outer in plan["outer_splits"]:
        number = int(outer["outer"]); cal = list(map(str, outer["cal_ids"])); held = list(map(str, outer["held_ids"]))
        ycal = read_labels(cfg["labels"], cal)
        for seed in cfg["recipe"]["seeds"]:
            for arm in ARMS:
                key = f"o{number}_{arm}_seed{seed}"
                value = raw[key + "_raw"]
                recipe = fit_block_calibration_v2(ycal, value[:len(cal)], value[:len(cal), :10])
                frozen[key + "_binary"] = apply_block_calibration_v2(value, value[:, :10], recipe)
                recipes.append({"outer": number, "seed": seed, "arm": arm, "recipe": recipe, "calibration_ids_sha256": ids_sha256(cal), "held_ids_sha256": ids_sha256(held)})
    frozen_path = out / "recipes_binaries_before_held_labels.npz"
    np.savez_compressed(frozen_path, **frozen)
    recipe_path = out / "calibration_recipes.json"; write_json(recipe_path, recipes)
    stage_path = out / "recipes_complete_before_held_labels.json"
    frozen_sha_start, recipes_sha_start = sha(frozen_path), sha(recipe_path)
    write_json(stage_path, {"status": "completed", "raw_sha256": raw_sha_start, "binaries_sha256": frozen_sha_start, "recipes_sha256": recipes_sha_start, "config_sha256": sha(args.config), "recipes": len(recipes)})
    # Stage 3: held labels only after every recipe and binary is written.
    recheck_pins(cfg, args.config, config_sha_start)
    per_run, comparisons, pooled_raw, pooled_reconciled, pooled_binary, pooled_y, pooled_fold, pooled_ids = {}, [], {seed: {arm: [] for arm in ARMS} for seed in cfg["recipe"]["seeds"]}, {seed: {arm: [] for arm in ARMS} for seed in cfg["recipe"]["seeds"]}, {seed: {arm: [] for arm in ARMS} for seed in cfg["recipe"]["seeds"]}, [], [], []
    for outer in plan["outer_splits"]:
        number = int(outer["outer"]); held = list(map(str, outer["held_ids"])); yheld = read_labels(cfg["labels"], held)
        for seed in cfg["recipe"]["seeds"]:
            row = {}
            for arm in ARMS:
                key = f"o{number}_{arm}_seed{seed}"; recipe = next(x["recipe"] for x in recipes if x["outer"] == number and x["seed"] == seed and x["arm"] == arm)
                held_raw = raw[key + "_raw"][len(outer["cal_ids"]):]
                held_binary = frozen[key + "_binary"][len(outer["cal_ids"]):]
                row[arm] = metrics(yheld, held_raw, held_binary, recipe)
                pooled_raw[seed][arm].append(held_raw)
                pooled_reconciled[seed][arm].append(enforce_quality_consistency(held_raw, recipe["quality"]["alpha"], recipe["quality"]["rule"]))
                pooled_binary[seed][arm].append(held_binary)
            per_run[f"o{number}_seed{seed}"] = row
            comparisons.append({"outer": number, "seed": seed, "comparison": "stack7_kd-hard", "score_delta": row["stack7_kd"]["score"]["score"] - row["hard"]["score"]["score"], "quality_f1_delta": row["stack7_kd"]["score"]["quality_f1"] - row["hard"]["score"]["quality_f1"], "weighted_defect_f1_delta": row["stack7_kd"]["score"]["artefacts_f1"] - row["hard"]["score"]["artefacts_f1"]})
        pooled_y.append(yheld); pooled_fold.extend([number] * len(held)); pooled_ids.extend(held)
    def bootstrap_delta(y, candidate, baseline, fold, seed):
        rng = np.random.default_rng(seed); values = []
        for _ in range(1000):
            index = np.concatenate([rng.choice(np.flatnonzero(fold == outer), int((fold == outer).sum()), replace=True) for outer in range(3)])
            values.append(competition_score(y[index], candidate[index])["score"] - competition_score(y[index], baseline[index])["score"])
        return {"bootstrap_reps": 1000, "bootstrap_seed": seed, "score_delta_ci95": np.quantile(values, [.025, .975]).tolist()}
    ypool = np.concatenate(pooled_y); fold = np.asarray(pooled_fold, dtype=np.int8); pooled = {}
    for seed in cfg["recipe"]["seeds"]:
        pooled["seed" + str(seed)] = {}
        for arm in ARMS:
            p = np.concatenate(pooled_raw[seed][arm]); r = np.concatenate(pooled_reconciled[seed][arm]); b = np.concatenate(pooled_binary[seed][arm])
            pooled["seed" + str(seed)][arm] = metrics(ypool, p, b, reconciled=r)
        comparisons.append({"pooled_outer_held": True, "seed": seed, "comparison": "stack7_kd-hard", "score_delta": pooled["seed" + str(seed)]["stack7_kd"]["score"]["score"] - pooled["seed" + str(seed)]["hard"]["score"]["score"], "quality_f1_delta": pooled["seed" + str(seed)]["stack7_kd"]["score"]["quality_f1"] - pooled["seed" + str(seed)]["hard"]["score"]["quality_f1"], "weighted_defect_f1_delta": pooled["seed" + str(seed)]["stack7_kd"]["score"]["artefacts_f1"] - pooled["seed" + str(seed)]["hard"]["score"]["artefacts_f1"], **bootstrap_delta(ypool, np.concatenate(pooled_binary[seed]["stack7_kd"]), np.concatenate(pooled_binary[seed]["hard"]), fold, 20260910 + seed)})
    payload = dict(raw); payload.update({key: value for key, value in frozen.items() if key != "item_id"})
    if len(pooled_ids) != 8964 or len(set(pooled_ids)) != 8964 or set(pooled_ids) != set(all_ids):
        raise ValueError("pooled outer-held ID coverage")
    pooled_loc = {item: pos for pos, item in enumerate(pooled_ids)}
    pooled_order = np.asarray([pooled_loc[item] for item in all_ids], dtype=np.int64)
    payload["pooled_item_id"] = np.asarray(all_ids, dtype="U36")
    payload["pooled_outer_fold"] = fold[pooled_order]
    for seed in cfg["recipe"]["seeds"]:
        for arm in ARMS:
            key = f"pooled_oof_{arm}_seed{seed}"
            payload[key + "_raw"] = np.concatenate(pooled_raw[seed][arm])[pooled_order]
            payload[key + "_reconciled"] = np.concatenate(pooled_reconciled[seed][arm])[pooled_order]
            payload[key + "_binary"] = np.concatenate(pooled_binary[seed][arm])[pooled_order]
    np.savez_compressed(out / "predictions.npz", **payload)
    recheck_pins(cfg, args.config, config_sha_start)
    checkpoint_hashes = {record["checkpoint"]: record["checkpoint_sha256"] for record in run_records}
    for path, expected in ((teacher_path, teacher_manifest["teacher_inputs_sha256"]), (raw_path, raw_sha_start), (frozen_path, frozen_sha_start), (recipe_path, recipes_sha_start), *checkpoint_hashes.items()):
        if sha(path) != expected:
            raise AssertionError("staged artifact or checkpoint changed")
    write_json(out / "results.json", {"status": "completed", "fits": len(run_records), "teacher": teacher_manifest, "training_runs": run_records, "per_outer_seed": per_run, "pooled_outer_held": pooled, "comparisons": comparisons, "raw_sha256": sha(raw_path), "frozen_sha256": sha(frozen_path), "recipes_sha256": sha(recipe_path), "config_sha256": sha(args.config), "input_sha256": cfg["input_sha256"], "seconds": time.monotonic() - started, "limitations": ["Teacher Stack7 meta is in-sample on outer dev, not cross-fitted at meta level.", "Outer folds are reused development data; this is not pristine external validation."]})


if __name__ == "__main__":
    main()
