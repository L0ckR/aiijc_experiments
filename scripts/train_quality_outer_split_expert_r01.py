"""Outer-fold, quality-only FrozenViewHead expert with label-staged evaluation."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score

from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score
from src.calibration_thresholds import optimize_f1_thresholds
from src.tabular_pipeline import assemble, cleaned_geometry


def sha(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ids_sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def load_ids(path: str | Path) -> list[str]:
    values = pd.read_csv(path, dtype={"item_id": str}, usecols=["item_id"])["item_id"].astype(str).tolist()
    if not values or len(values) != len(set(values)) or any(not value for value in values):
        raise ValueError(f"invalid IDs: {path}")
    return values


def cache_rows(cache: str | Path, cache_ids: str | Path, ids: list[str], width: int) -> np.ndarray:
    source_ids = load_ids(cache_ids)
    loc = pd.Index(source_ids).get_indexer(ids)
    if (loc < 0).any():
        raise ValueError(f"cache lacks requested IDs: {cache}")
    value = np.asarray(np.load(cache, mmap_mode="r")[loc], dtype=np.float32)
    if value.shape != (len(ids), 6, width) or not np.isfinite(value).all():
        raise ValueError(f"bad cache shape/values: {cache}")
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    if (norm <= 0).any() or not np.isfinite(norm).all():
        raise ValueError(f"nonpositive visual norm: {cache}")
    return value / norm


def visual_features(dino: np.ndarray, siglip: np.ndarray) -> np.ndarray:
    if dino.shape[:2] != siglip.shape[:2] or dino.shape[1] != 6:
        raise ValueError("six-view cache contract")
    value = np.concatenate([dino, siglip], axis=-1) / np.sqrt(2.0)
    if value.shape[-1] != 3840 or not np.isfinite(value).all():
        raise ValueError("visual feature contract")
    return value.astype(np.float32, copy=False)


def fit_transform_geometry(frame: pd.DataFrame, fit_ids: list[str], predict_ids: list[str], columns: list[str]) -> tuple[np.ndarray, dict]:
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("geometry column contract")
    ids = fit_ids + predict_ids
    if len(ids) != len(set(ids)) or any(item not in frame.index for item in ids):
        raise ValueError("geometry ID coverage")
    raw = frame.loc[ids, columns].replace([np.inf, -np.inf], np.nan).astype(float)
    fit = raw.iloc[:len(fit_ids)]
    median = fit.median(axis=0).fillna(0.0)
    filled = raw.fillna(median)
    mean = filled.iloc[:len(fit_ids)].mean(axis=0)
    std = filled.iloc[:len(fit_ids)].std(axis=0, ddof=0).clip(lower=1e-6)
    values = np.clip((filled.to_numpy(np.float32) - mean.to_numpy(np.float32)) / std.to_numpy(np.float32), -10.0, 10.0)
    if values.shape != (len(ids), len(columns)) or not np.isfinite(values).all():
        raise ValueError("nonfinite transformed geometry")
    scaler = {"columns": columns, "median": median.to_numpy(np.float32), "mean": mean.to_numpy(np.float32), "std": std.to_numpy(np.float32), "fit_ids_sha256": ids_sha(fit_ids)}
    return values.astype(np.float32), scaler


def fixed_orders(seed: int, rows: int, epochs: int) -> list[np.ndarray]:
    generator = torch.Generator().manual_seed(seed)
    return [torch.randperm(rows, generator=generator).numpy().astype(np.int32) for _ in range(epochs)]


def predict(model: FrozenViewHead, views: np.ndarray, geometry: np.ndarray) -> np.ndarray:
    model.eval(); chunks = []
    with torch.inference_mode():
        for offset in range(0, len(views), 64):
            chunks.append(torch.sigmoid(model(torch.from_numpy(views[offset:offset + 64]), torch.from_numpy(geometry[offset:offset + 64]))).cpu().numpy().reshape(-1))
    result = np.concatenate(chunks).astype(np.float64)
    if not np.isfinite(result).all() or (result < 0).any() or (result > 1).any():
        raise ValueError("invalid quality prediction")
    return result


def threshold_recipe(y: np.ndarray, probability: np.ndarray) -> dict:
    threshold = float(optimize_f1_thresholds(np.asarray(y, dtype=np.int8)[:, None], np.asarray(probability, dtype=np.float64)[:, None])[0])
    return {"schema": "ai_challenge.quality_threshold", "version": 2, "target_column": TARGET_COLUMNS[-1], "threshold": threshold, "fit_rows": int(len(y)), "method": "src.calibration_thresholds.optimize_f1_thresholds"}


def stats(y: np.ndarray, probability: np.ndarray, binary: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.uint8); binary = np.asarray(binary, dtype=np.uint8)
    return {"ap_raw": float(average_precision_score(y, probability)), "f1": float(f1_score(y, binary, zero_division=0)), "tp": int(((y == 1) & (binary == 1)).sum()), "fp": int(((y == 0) & (binary == 1)).sum()), "fn": int(((y == 1) & (binary == 0)).sum()), "positives": int(y.sum()), "binary_positive": int(binary.sum())}


def read_quality(labels_path: str | Path, ids: list[str]) -> np.ndarray:
    table = pd.read_csv(labels_path, dtype={"item_id": str}, usecols=["item_id", TARGET_COLUMNS[-1]]).set_index("item_id")
    if table.index.duplicated().any() or any(item not in table.index for item in ids):
        raise ValueError("label ID contract")
    raw = table.loc[ids, TARGET_COLUMNS[-1]].to_numpy()
    if not np.isin(raw, [0, 1]).all():
        raise ValueError("quality must be binary before cast")
    return raw.astype(np.int8)


def read_all_labels(labels_path: str | Path, ids: list[str]) -> np.ndarray:
    table = pd.read_csv(labels_path, dtype={"item_id": str}, usecols=["item_id", *TARGET_COLUMNS]).set_index("item_id")
    if table.index.duplicated().any() or table.index.tolist() != ids:
        raise ValueError("canonical full-label ID/order contract")
    raw = table.loc[ids, TARGET_COLUMNS].to_numpy()
    if raw.shape != (len(ids), 11) or not np.isin(raw, [0, 1]).all():
        raise ValueError("canonical labels must be binary before cast")
    return raw.astype(np.int8)


def scaler_sha(scaler: dict) -> str:
    payload = b"\0".join(["\n".join(scaler["columns"]).encode(), scaler["median"].tobytes(), scaler["mean"].tobytes(), scaler["std"].tobytes(), scaler["fit_ids_sha256"].encode()])
    return hashlib.sha256(payload).hexdigest()


def check_config(cfg: dict, config_path: Path) -> None:
    recipe = {"epochs": 8, "batch_size": 64, "learning_rate": .0005, "weight_decay": .01, "threads": 4, "width": 128, "seeds": [42, 43], "outer_folds": [0, 1, 2]}
    if cfg["recipe"] != recipe or cfg["config_path"] != str(config_path):
        raise ValueError("fixed recipe/config path mismatch")
    mandatory = {"scripts/train_quality_outer_split_expert_r01.py", "src/frozen_view_head.py", "src/tabular_pipeline.py", "src/calibration_thresholds.py", "src/config.py", "src/metrics.py", cfg["splits"], cfg["evaluation_predictions"], cfg["labels"], cfg["dino_cache"], cfg["dino_ids"], cfg["siglip_cache"], cfg["siglip_ids"], cfg["geometry_preprocessing"], *(str(Path(cfg["data_root"]) / f"train_{name}.csv") for name in ("features", "topology", "stat_v1"))}
    if not mandatory.issubset(cfg["input_sha256"]):
        raise ValueError("missing input pins")
    for path, digest in cfg["input_sha256"].items():
        if sha(path) != digest:
            raise ValueError("changed pin: " + path)


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True); args = parser.parse_args()
    cfg = json.loads(args.config.read_text()); check_config(cfg, args.config)
    torch.set_num_threads(4)
    out, models = Path(cfg["output"]), Path(cfg["models"])
    if out.exists() or models.exists():
        raise FileExistsError("fresh output/model directories required")
    splits = json.loads(Path(cfg["splits"]).read_text())["outer_splits"]
    if len(splits) != 3 or [len(x["dev_ids"]) for x in splits] != [3976, 4025, 3974] or [len(x["cal_ids"]) for x in splits] != [1985, 1974, 1994] or [len(x["held_ids"]) for x in splits] != [3003, 2965, 2996]:
        raise ValueError("outer split cardinality")
    all_ids = load_ids(cfg["labels"])
    if len(all_ids) != 8964 or len(set(all_ids)) != 8964:
        raise ValueError("canonical label IDs")
    held = [item for split in splits for item in split["held_ids"]]
    if len(held) != 8964 or len(set(held)) != 8964 or set(held) != set(all_ids):
        raise ValueError("held partition coverage")
    dino = cache_rows(cfg["dino_cache"], cfg["dino_ids"], all_ids, 1536)
    siglip = cache_rows(cfg["siglip_cache"], cfg["siglip_ids"], all_ids, 2304)
    visual = visual_features(dino, siglip); id_loc = {item: index for index, item in enumerate(all_ids)}
    static = json.loads(Path(cfg["geometry_preprocessing"]).read_text()); columns = list(static["columns"])
    if len(columns) != 766:
        raise ValueError("static 766 geometry column contract")
    frame = cleaned_geometry(assemble(Path(cfg["data_root"]), "train")[0])
    if not frame.index.is_unique or any(column not in frame.columns for column in columns):
        raise ValueError("geometry static columns unavailable")
    with np.load(cfg["evaluation_predictions"], allow_pickle=False) as nested:
        baseline_ids = nested["item_id"].astype(str).tolist(); baseline_binary = nested["stack7_binary"].astype(np.uint8)
    if baseline_ids != all_ids or baseline_binary.shape != (8964, 11):
        raise ValueError("nested stack7 baseline identity")
    out.mkdir(parents=True); models.mkdir(parents=True)
    raw = {"canonical_item_id": np.asarray(all_ids, dtype="U36")}; runs = []; start = time.monotonic()
    # Only dev quality labels are selected until every checkpoint and raw cal/held tensor is frozen.
    for split in splits:
        outer = int(split["outer"]); dev_ids, cal_ids, held_ids = [list(map(str, split[key])) for key in ("dev_ids", "cal_ids", "held_ids")]
        ydev = read_quality(cfg["labels"], dev_ids)
        fit_indices = np.asarray([id_loc[item] for item in dev_ids]); cal_indices = np.asarray([id_loc[item] for item in cal_ids]); held_indices = np.asarray([id_loc[item] for item in held_ids])
        geometry, scaler = fit_transform_geometry(frame, dev_ids, cal_ids + held_ids, columns)
        gdev, gcal, gheld = geometry[:len(dev_ids)], geometry[len(dev_ids):len(dev_ids)+len(cal_ids)], geometry[len(dev_ids)+len(cal_ids):]
        pos_weight = torch.tensor(np.sqrt((len(ydev) - ydev.sum()) / max(ydev.sum(), 1)).clip(.75, 6), dtype=torch.float32)
        for seed in cfg["recipe"]["seeds"]:
            torch.manual_seed(seed); np.random.seed(seed)
            initial_model = FrozenViewHead(3840, 766, targets=1, width=128); initial = copy.deepcopy(initial_model.state_dict())
            initial_sha = hashlib.sha256(b"".join(value.detach().cpu().numpy().tobytes() for value in initial.values())).hexdigest()
            orders = fixed_orders(seed, len(dev_ids), 8); order_path = out / f"outer{outer}_seed{seed}_orders.npz"; np.savez_compressed(order_path, **{f"epoch{epoch+1}": order for epoch, order in enumerate(orders)})
            torch.manual_seed(seed); np.random.seed(seed)
            model = FrozenViewHead(3840, 766, targets=1, width=128); model.load_state_dict(initial)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01); scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)
            history = []
            for epoch_order in orders:
                model.train(); losses = []
                for offset in range(0, len(epoch_order), 64):
                    take = epoch_order[offset:offset+64]; optimizer.zero_grad(set_to_none=True)
                    logits = model(torch.from_numpy(visual[fit_indices[take]]), torch.from_numpy(gdev[take])).reshape(-1)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(ydev[take]).float(), pos_weight=pos_weight)
                    if not torch.isfinite(loss): raise ValueError("nonfinite training loss")
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True); optimizer.step(); losses.append(float(loss.detach()))
                scheduler.step(); history.append(float(np.mean(losses)))
            checkpoint = models / f"outer{outer}_seed{seed}.pt"
            torch.save({"model": model.state_dict(), "outer_fold": outer, "seed": seed, "training_ids": dev_ids, "calibration_ids": cal_ids, "held_ids": held_ids, "image_dim": 3840, "geometry_dim": 766, "targets": 1, "width": 128, "epochs": 8, "positive_weight": float(pos_weight), "geometry_preprocessing": scaler, "initial_sha256": initial_sha, "orders_sha256": sha(order_path), "config_sha256": sha(args.config)}, checkpoint)
            pcal, pheld = predict(model, visual[cal_indices], gcal), predict(model, visual[held_indices], gheld)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False); restored = FrozenViewHead(3840, 766, targets=1, width=128); restored.load_state_dict(saved["model"])
            rcal, rheld = predict(restored, visual[cal_indices], gcal), predict(restored, visual[held_indices], gheld)
            replay = float(max(np.abs(pcal - rcal).max(), np.abs(pheld - rheld).max()))
            if replay != 0.0: raise AssertionError("CPU checkpoint replay must be exact")
            raw[f"o{outer}_s{seed}_cal_id"] = np.asarray(cal_ids, dtype="U36"); raw[f"o{outer}_s{seed}_held_id"] = np.asarray(held_ids, dtype="U36"); raw[f"o{outer}_s{seed}_p_cal"] = pcal; raw[f"o{outer}_s{seed}_p_held"] = pheld
            runs.append({"outer_fold": outer, "seed": seed, "checkpoint": str(checkpoint), "checkpoint_sha256": sha(checkpoint), "orders": str(order_path), "orders_sha256": sha(order_path), "initial_sha256": initial_sha, "training_ids_sha256": ids_sha(dev_ids), "calibration_ids_sha256": ids_sha(cal_ids), "held_ids_sha256": ids_sha(held_ids), "geometry_scaler_fit_ids_sha256": scaler["fit_ids_sha256"], "geometry_scaler_sha256": scaler_sha(scaler), "cpu_reload_replay_max_abs": replay, "loss_history": history, "geometry_scaler": scaler})
    raw_path = out / "raw_cal_held_before_calibration_labels.npz"; np.savez_compressed(raw_path, **raw)
    training_metadata = [{key: value for key, value in run.items() if key != "geometry_scaler"} for run in runs]
    (out / "training_runs_before_calibration.json").write_text(json.dumps(training_metadata, indent=2, allow_nan=False) + "\n")
    # Calibration labels enter only after all six raw tensors/reload attestations are immutable.
    frozen = {}; recipes = []
    for run in runs:
        outer, seed = run["outer_fold"], run["seed"]; split = splits[outer]; cal_ids, held_ids = list(map(str, split["cal_ids"])), list(map(str, split["held_ids"]))
        ycal = read_quality(cfg["labels"], cal_ids); pcal, pheld = raw[f"o{outer}_s{seed}_p_cal"], raw[f"o{outer}_s{seed}_p_held"]
        recipe = threshold_recipe(ycal, pcal); quality_binary = (pheld >= recipe["threshold"]).astype(np.uint8)
        defect_binary = baseline_binary[[id_loc[item] for item in held_ids], :10]
        final = np.column_stack([defect_binary, quality_binary]).astype(np.uint8)
        if not np.array_equal(final[:, :10], defect_binary): raise AssertionError("defect binary splice")
        frozen[f"o{outer}_s{seed}_held_id"] = np.asarray(held_ids, dtype="U36"); frozen[f"o{outer}_s{seed}_quality_binary"] = quality_binary; frozen[f"o{outer}_s{seed}_spliced_binary"] = final
        recipes.append({"outer_fold": outer, "seed": seed, "recipe": recipe, "defect_binary_source": cfg["evaluation_predictions"], "defect_binary_exact": True})
    frozen_path = out / "recipes_and_binaries_before_held_labels.npz"; np.savez_compressed(frozen_path, **frozen)
    (out / "quality_threshold_recipes.json").write_text(json.dumps(recipes, indent=2, allow_nan=False) + "\n")
    # Held labels enter last, after every threshold and binary is frozen.
    canonical_labels = read_all_labels(cfg["labels"], all_ids)
    with np.load(cfg["evaluation_predictions"], allow_pickle=False) as nested:
        baseline_labels = nested["labels"]
    if baseline_labels.shape != (8964, 11) or not np.array_equal(baseline_labels.astype(np.int8), canonical_labels):
        raise ValueError("nested baseline label schema")
    baseline_score = competition_score(baseline_labels.astype(np.int8), baseline_binary)
    if abs(baseline_score["score"] - cfg["baseline_score"]) > 1e-12:
        raise AssertionError("nested reference score replay")
    records = []; pooled = {}
    for seed in cfg["recipe"]["seeds"]:
        seed_binary = np.empty((8964, 11), dtype=np.uint8); seed_probability = np.empty(8964, dtype=np.float64)
        seen = np.zeros(8964, dtype=bool)
        for outer, split in enumerate(splits):
            held_ids = list(map(str, split["held_ids"])); loc = np.asarray([id_loc[item] for item in held_ids]); yheld = read_quality(cfg["labels"], held_ids)
            binary, probability = frozen[f"o{outer}_s{seed}_spliced_binary"], raw[f"o{outer}_s{seed}_p_held"]
            seed_binary[loc] = binary; seed_probability[loc] = probability; seen[loc] = True
            base = baseline_binary[loc]
            records.append({"outer_fold": outer, "seed": seed, "rows": len(loc), "quality": stats(yheld, probability, binary[:, -1]), "full_score": competition_score(baseline_labels[loc], binary), "baseline_score": competition_score(baseline_labels[loc], base), "score_delta": competition_score(baseline_labels[loc], binary)["score"] - competition_score(baseline_labels[loc], base)["score"], "exact_ten_defects": bool(np.array_equal(binary[:, :10], base[:, :10]))})
        if not seen.all(): raise AssertionError("pooled held coverage")
        pooled[seed] = {"quality": stats(baseline_labels[:, -1], seed_probability, seed_binary[:, -1]), "full_score": competition_score(baseline_labels, seed_binary), "baseline_score": baseline_score, "score_delta": competition_score(baseline_labels, seed_binary)["score"] - baseline_score["score"], "held_union_exact_once": True}
        frozen[f"seed{seed}_pooled_binary"] = seed_binary; frozen[f"seed{seed}_pooled_quality_raw"] = seed_probability
    np.savez_compressed(out / "pooled_spliced_predictions.npz", item_id=np.asarray(all_ids, dtype="U36"), **frozen)
    result = {"status": "completed", "fits": 6, "baseline_score": baseline_score, "records": records, "pooled": pooled, "raw_artifact_sha256": sha(raw_path), "frozen_artifact_sha256": sha(frozen_path), "config_sha256": sha(args.config), "input_sha256": cfg["input_sha256"], "seconds": time.monotonic() - start, "protocol": "Each outer expert fits only its dev rows. All six raw cal/held outputs and exact CPU checkpoint reloads are saved before any calibration target; all direct-calibration quality thresholds and defect-preserving final binaries are saved before held targets.", "limitations": ["Original outer folds and their feature/model history are reused development evidence, not pristine validation.", "Only quality is replaced; ten stack7 defect binaries are bytewise retained.", "No learned blending, refit, test prediction, or submission is performed."]}
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
