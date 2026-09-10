"""Fixed outer0 paired continuation of the audited KD40 SigLIP student.

Both arms use GPU FP32 heads, B1/accum8, identical orders and the same teacher.
A fresh live frozen-encoder cache removes redundant forwards in the control.
No calibration labels are read until all four final raw outputs are frozen.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from timm.layers import set_reentrant_ckpt
from torch.utils.data import Subset

from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.nested_seven_gpu_producer_v2 import load_external
from scripts.probe_siglip_kd_continuation_r01 import descriptor
from scripts.train_nested_stack7_distill_r01 import (
    cache_rows, fixed_orders, loss_for_arm, metrics, read_labels, sha,
    teacher_target_at_temperature, write_json,
)
from scripts.train_v2 import loader, seed_everything
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.data_v2 import MultiViewDatasetStrict
from src.dino_stat_net_v2 import DinoStatNetV2
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.nested_seven_contract import ids_sha256, validate_plan
from src.precision_contract import apply_precision_contract, training_precision_contract
from src.tabular_pipeline import assemble, cleaned_geometry
from src.training_contracts import OptimizerUpdateAudit, accumulation_weight, microbatch_sizes

ARMS = ("head", "last4")
RECIPE = {"outer": 0, "seeds": [42, 43], "arms": list(ARMS), "epochs": 3,
          "batch_size": 1, "accumulation": 8, "head_lr": 5e-5,
          "backbone_lr": 1e-5, "weight_decay": .01, "gradient_clip": 5.,
          "temperature": 2., "hard_weight": .5, "soft_weight": .5,
          "workers": 2, "replay_rows": 16, "parity_rows": 8,
          "parity_tolerance": 1e-6, "width": 256}


def validate_partition(outer):
    parts = [list(outer[k]) for k in ("dev_ids", "cal_ids", "held_ids")]
    if [len(x) for x in parts] != [3976, 1985, 3003]:
        raise ValueError("fixed outer0 partition sizes")
    if len(set(sum(parts, []))) != 8964:
        raise ValueError("duplicate or overlapping split IDs")
    return parts


def verify_pins(cfg, config_path, config_sha):
    if sha(config_path) != config_sha or cfg["training"] != RECIPE:
        raise ValueError("fixed configuration changed")
    for path, digest in cfg["input_sha256"].items():
        if sha(path) != digest:
            raise ValueError("input changed: " + path)


def verify_parent(checkpoint, seed, dev, cal, held, teacher_sha):
    if (checkpoint["outer"], checkpoint["seed"], checkpoint["arm"], checkpoint["epochs"]) != (0, seed, "stack7_kd", 40):
        raise ValueError("wrong parent endpoint")
    for key, ids in (("training_ids", dev), ("calibration_ids", cal), ("held_ids", held)):
        if checkpoint[key] != ids or checkpoint[key + "_sha256"] != ids_sha256(ids):
            raise ValueError("wrong parent partition: " + key)
    if checkpoint["teacher_inputs_sha256"] != teacher_sha or checkpoint["geometry_preprocessing"]["fit_ids_sha256"] != ids_sha256(dev):
        raise ValueError("wrong parent teacher or geometry provenance")


def same_preprocessing(left, right):
    if set(left) != set(right):
        return False
    return all(np.array_equal(left[k], right[k]) if isinstance(left[k], np.ndarray) or isinstance(right[k], np.ndarray)
               else left[k] == right[k] for k in left)


def make_model(cfg, parent, depth):
    model = DinoStatNetV2(766, 384, False, depth, backbone=cfg["backbone"]["backbone"])
    load_external(model.backbone, cfg["backbone"])
    model.head.load_state_dict(parent["model"], strict=True)
    model.backbone.set_grad_checkpointing(True)
    actual = {n for n, p in model.backbone.named_parameters() if p.requires_grad}
    expected = {n for n, _ in model.backbone.named_parameters()
                if depth and (n.startswith("norm.") or any(n.startswith(f"blocks.{i}.") for i in range(23, 27)))}
    if actual != expected or len(model.backbone.blocks) != 27:
        raise ValueError("trainable backbone parameter set")
    return model.cuda().eval()


def optimizer_for(model, arm):
    groups = [{"params": model.head.parameters() if hasattr(model, "head") else model.parameters(), "lr": RECIPE["head_lr"]}]
    if arm == "last4":
        groups.insert(0, {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": RECIPE["backbone_lr"]})
    return torch.optim.AdamW(groups, weight_decay=RECIPE["weight_decay"])


@torch.inference_mode()
def predict_head(model, views, geometry):
    model.eval()
    return np.concatenate([model(views[i:i+1], geometry[i:i+1]).sigmoid().cpu().numpy() for i in range(len(views))])


@torch.inference_mode()
def predict_live(model, dataset, indices, expected_ids):
    model.eval()
    values, seen = [], []
    for batch in loader(Subset(dataset, indices), 1, RECIPE["workers"]):
        values.append(model(batch["images"].cuda(non_blocking=True), batch["geometry"].cuda(non_blocking=True)).sigmoid().cpu().numpy())
        seen.extend(batch["item_id"])
        if len(seen) % 512 == 0:
            print(json.dumps({"stage": "live_inference_without_target_use", "rows": len(seen), "total": len(indices)}), flush=True)
    if seen != expected_ids:
        raise ValueError("live prediction order mismatch")
    return np.concatenate(values)


def update_parity(model, ds, views, geometry, hard, teacher, criterion, seed):
    """One discarded train-only optimizer update, reset state/RNG for each path."""
    initial = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}
    images = [ds[i]["images"].unsqueeze(0).cuda() for i in range(8)]
    outputs = []
    for live in (False, True):
        model.head.load_state_dict(initial, strict=True)
        model.train(); model.backbone.eval()
        opt = optimizer_for(model, "head")
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        seed_everything(seed)
        opt.zero_grad(set_to_none=True)
        losses = []
        for i in range(8):
            logits = model(images[i], geometry[i:i+1]) if live else model.head(views[i:i+1], geometry[i:i+1])
            loss = loss_for_arm(logits, hard[i:i+1], teacher[i:i+1], criterion, "stack7_kd", 2.)
            losses.append(float(loss.detach()))
            scaler.scale(loss / 8).backward()
        scaler.unscale_(opt)
        grads = {k: p.grad.detach().cpu().clone() for k, p in model.head.named_parameters()}
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        before = scaler.get_scale(); scaler.step(opt); scaler.update()
        if scaler.get_scale() < before:
            raise ValueError("parity update skipped")
        outputs.append((np.asarray(losses), grads, {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}))
        del opt, scaler
    loss_delta = float(np.max(np.abs(outputs[0][0] - outputs[1][0])))
    grad_delta = max(float((outputs[0][1][k] - outputs[1][1][k]).abs().max()) for k in outputs[0][1])
    state_delta = max(float((outputs[0][2][k] - outputs[1][2][k]).abs().max()) for k in outputs[0][2])
    record = {"seed": seed, "rows": 8, "loss_max_abs": loss_delta, "gradient_max_abs": grad_delta,
              "state_max_abs": state_delta, "tolerance": RECIPE["parity_tolerance"], "scope": "discarded own-dev update"}
    model.head.load_state_dict(initial, strict=True); model.eval()
    if max(loss_delta, grad_delta, state_delta) > RECIPE["parity_tolerance"]:
        raise ValueError("cached/live head update mismatch: " + json.dumps(record))
    return record


def train_arm(model, arm, ds, views, geometry, hard, teacher, criterion, orders, dev, seed, out):
    optimizer = optimizer_for(model, arm)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    audit, losses, gradients = OptimizerUpdateAudit(), [], None
    sizes = microbatch_sizes(len(dev), 1)
    started = time.monotonic()
    seed_everything(seed)
    torch.cuda.reset_peak_memory_stats()
    for epoch, order in enumerate(orders, 1):
        model.train()
        if arm == "last4": model.backbone.eval()
        iterator = iter(loader(Subset(ds, order.tolist()), 1, RECIPE["workers"], seed=seed)) if arm == "last4" else None
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.
        for step, row in enumerate(order):
            row = int(row)
            if iterator is None:
                logits = model(views[row:row+1], geometry[row:row+1])
            else:
                batch = next(iterator)
                if batch["item_id"] != [dev[row]]: raise ValueError("training row mismatch")
                logits = model(batch["images"].cuda(non_blocking=True), geometry[row:row+1])
            loss = loss_for_arm(logits, hard[row:row+1], teacher[row:row+1], criterion, "stack7_kd", 2.)
            if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
            total_loss += float(loss.detach())
            scaler.scale(loss * accumulation_weight(step, sizes, 8)).backward()
            if (step + 1) % 8 == 0 or step + 1 == len(order):
                scaler.unscale_(optimizer)
                if arm == "last4" and gradients is None:
                    gradients = {}
                    for b in range(23, 27):
                        gs = [p.grad.float() for p in model.backbone.blocks[b].parameters() if p.grad is not None]
                        norm = float(torch.sqrt(sum(g.square().sum() for g in gs)))
                        if not np.isfinite(norm) or norm <= 0: raise FloatingPointError("invalid suffix gradients")
                        gradients[str(b)] = norm
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                if not torch.isfinite(norm) or norm <= 0: raise FloatingPointError("invalid gradient norm")
                before = scaler.get_scale(); scaler.step(optimizer); scaler.update()
                audit.record_scaler(before, scaler.get_scale())
                if audit.skipped: raise FloatingPointError("skipped optimizer update")
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 512 == 0 or step + 1 == len(order):
                progress = {"pid": os.getpid(), "stage": "training_dev_only", "seed": seed, "arm": arm, "epoch": epoch,
                            "rows": step+1, "updates": audit.as_dict(), "loss_mean": total_loss/(step+1), "seconds": time.monotonic()-started}
                write_json(out / "progress.json", progress); print(json.dumps(progress), flush=True)
        scheduler.step(); losses.append(total_loss / len(order))
        del iterator
    torch.cuda.synchronize()
    if audit.successful != 1491: raise ValueError("wrong successful update count")
    return {"training_seconds": time.monotonic()-started, "updates": audit.as_dict(), "loss_history": losses,
            "first_gradient_norms": gradients, "peak_allocated_bytes": torch.cuda.max_memory_allocated()}


def main(config_path):
    cfg = json.loads(config_path.read_text()); config_sha = sha(config_path)
    verify_pins(cfg, config_path, config_sha)
    out, models = Path(cfg["output"]), Path(cfg["models"])
    if out.exists() or models.exists(): raise FileExistsError("fresh output and model paths required")
    out.mkdir(parents=True); models.mkdir(parents=True)
    started = time.monotonic()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    set_reentrant_ckpt(False)
    seed_everything(42); apply_precision_contract(training_precision_contract())
    plan = json.loads(Path(cfg["splits"]).read_text()); validate_plan(plan)
    dev, cal, held = validate_partition(plan["outer_splits"][0]); ids = dev + cal + held
    parents = {s: torch.load(cfg["parents"][str(s)], map_location="cpu", weights_only=False) for s in RECIPE["seeds"]}
    for seed, parent in parents.items(): verify_parent(parent, seed, dev, cal, held, sha(cfg["teacher"]))
    if not same_preprocessing(parents[42]["geometry_preprocessing"], parents[43]["geometry_preprocessing"]):
        raise ValueError("parent geometry differs across seed")
    preprocessing = parents[42]["geometry_preprocessing"]
    g = transform_geometry(cleaned_geometry(assemble(Path(cfg["data_root"]), "train")[0]), ids, preprocessing)
    gf = pd.DataFrame(g, columns=preprocessing["columns"]); gf.insert(0, "item_id", ids)
    images = {item: Path(cfg["image_root"]) / (item + ".png") for item in ids}
    image_hashes = {item: sha(path) for item, path in images.items()}
    if image_hashes != json.loads(Path(cfg["image_hash_manifest"]).read_text()):
        raise ValueError("image bytes differ from preregistered manifest")
    write_json(out / "image_hashes_before_training.json", image_hashes)
    ds = MultiViewDatasetStrict(pd.DataFrame({"item_id": ids}), images, gf, 384, False, "none")
    ds.transform = cache_transform(json.loads(Path(cfg["cache_config"]).read_text()))
    # A fresh cache uses every row's fixed encoder but no cal/held targets.
    encoder = make_model(cfg, parents[42], 0)
    live_path = models / "initial_live_descriptors.npy"
    live = np.lib.format.open_memmap(live_path, mode="w+", dtype=np.float16, shape=(8964, 6, 2304))
    cache_started = time.monotonic()
    with torch.inference_mode():
        for i, batch in enumerate(loader(ds, 1, RECIPE["workers"])):
            if batch["item_id"] != [ids[i]]: raise ValueError("cache row order")
            live[i] = descriptor(encoder.backbone, batch["images"].cuda(non_blocking=True)).cpu().numpy()[0]
            if (i+1) % 512 == 0 or i+1 == len(ids):
                p = {"pid": os.getpid(), "stage": "fixed_encoder_cache_without_eval_labels", "rows": i+1, "total": len(ids), "seconds": time.monotonic()-cache_started}
                write_json(out / "progress.json", p); print(json.dumps(p), flush=True)
    live.flush()
    historical = cache_rows(cfg["cache"], cfg["cache_ids"], ids)
    drift = float(np.abs(live.astype(np.float32) - historical).max())
    del historical
    np.save(models / "initial_live_descriptor_ids.npy", np.asarray(ids))
    live_sha = sha(live_path)
    write_json(out / "cache_before_training.json", {"rows": len(ids), "descriptor_max_abs_vs_historical": drift,
               "cache": str(live_path), "sha256": live_sha, "seconds": time.monotonic()-cache_started})
    v = torch.from_numpy(np.array(live, dtype=np.float32)).cuda(); geometry = torch.from_numpy(g).cuda()
    ydev = read_labels(cfg["labels"], dev)
    hard = torch.from_numpy(ydev).float().cuda()
    with np.load(cfg["teacher"], allow_pickle=False) as z:
        if z["o0_item_id"].astype(str).tolist() != dev: raise ValueError("teacher IDs")
        t = z["o0_teacher_target_t2"].copy()
        if not np.array_equal(t, teacher_target_at_temperature(z["o0_teacher_probability"], 2.)): raise ValueError("teacher temperature")
    if t.shape != ydev.shape or not np.isfinite(t).all() or (t < 0).any() or (t > 1).any(): raise ValueError("teacher values")
    teacher = torch.from_numpy(t).cuda()
    pw = torch.from_numpy(np.sqrt((len(dev)-ydev.sum(0))/np.maximum(ydev.sum(0), 1)).clip(.75, 6).astype(np.float32)).cuda()
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    parities = []
    for seed in RECIPE["seeds"]:
        encoder.head.load_state_dict(parents[seed]["model"], strict=True)
        parities.append(update_parity(encoder, ds, v, geometry, hard, teacher, criterion, seed))
    write_json(out / "cached_live_update_parity_before_training.json", parities)
    del encoder; gc.collect(); torch.cuda.empty_cache()
    orders = {s: fixed_orders(s, len(dev), 3) for s in RECIPE["seeds"]}
    for seed in orders: np.savez_compressed(out / f"seed{seed}_orders.npz", **{f"epoch{i+1}": a for i, a in enumerate(orders[seed])})
    raw = {"item_id": np.asarray(cal + held)}; records = []
    for seed in RECIPE["seeds"]:
        for arm in ARMS:
            seed_everything(seed)
            if arm == "head":
                model = FrozenViewHeadV2(2304, 766, width=256).cuda()
                model.load_state_dict(parents[seed]["model"], strict=True)
            else: model = make_model(cfg, parents[seed], 4)
            record = train_arm(model, arm, ds, v[:len(dev)], geometry[:len(dev)], hard, teacher, criterion, orders[seed], dev, seed, out)
            key = f"o0_{arm}_seed{seed}"
            probe_raw = predict_head(model, v[:16], geometry[:16]) if arm == "head" else predict_live(model, ds, list(range(16)), dev[:16])
            checkpoint = models / (key + ".pt")
            torch.save({"model": model.state_dict(), "outer": 0, "seed": seed, "arm": arm, "epochs": 3,
                        "training_ids": dev, "calibration_ids": cal, "held_ids": held,
                        "geometry_preprocessing": preprocessing, "teacher_sha256": sha(cfg["teacher"]),
                        "parent_sha256": sha(cfg["parents"][str(seed)]), "orders_sha256": sha(out / f"seed{seed}_orders.npz"),
                        "config_sha256": config_sha, "precision_contract": training_precision_contract(), **record}, checkpoint)
            # All published raw predictions are computed from a freshly loaded state.
            del model; gc.collect(); torch.cuda.empty_cache()
            if arm == "head": model = FrozenViewHeadV2(2304, 766, width=256).cuda()
            else: model = make_model(cfg, parents[seed], 4)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"], strict=True)
            replay = predict_head(model, v[:16], geometry[:16]) if arm == "head" else predict_live(model, ds, list(range(16)), dev[:16])
            error = float(np.abs(probe_raw - replay).max())
            if error > 1e-6: raise ValueError("checkpoint reload probe mismatch")
            value = predict_head(model, v[len(dev):], geometry[len(dev):]) if arm == "head" else predict_live(model, ds, list(range(len(dev), len(ids))), cal + held)
            if value.shape != (4988, 11) or not np.isfinite(value).all(): raise ValueError("final raw shape/values")
            raw[key + "_raw"] = value
            np.savez_compressed(out / (key + "_raw.npz"), item_id=np.asarray(cal+held), raw=value, reload_probe_raw=probe_raw)
            record.update(seed=seed, arm=arm, checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                          reload_probe_rows=16, reload_probe_max_abs=error, parent_sha256=sha(cfg["parents"][str(seed)]))
            records.append(record); write_json(out / "partial_training_runs.json", records)
            print(json.dumps({"stage": "endpoint_saved_without_cal_labels", "seed": seed, "arm": arm, "reload_max_abs": error}), flush=True)
            del model; gc.collect(); torch.cuda.empty_cache()
    raw_path = out / "all_raw_before_calibration.npz"; np.savez_compressed(raw_path, **raw)
    write_json(out / "training_runs_before_calibration.json", records)
    write_json(out / "raw_complete_before_calibration.json", {"rows": 4988, "runs": 4, "raw_sha256": sha(raw_path), "config_sha256": config_sha})
    verify_pins(cfg, config_path, config_sha)
    ycal = read_labels(cfg["labels"], cal)
    binaries = {"item_id": raw["item_id"]}; recipes = {}
    for seed in RECIPE["seeds"]:
        for arm in ARMS:
            key = f"o0_{arm}_seed{seed}"; value = raw[key + "_raw"]
            recipes[key] = fit_block_calibration_v2(ycal, value[:len(cal)], value[:len(cal), :10])
            binaries[key + "_binary"] = apply_block_calibration_v2(value, value[:, :10], recipes[key])
    recipe_path = out / "recipes.json"; write_json(recipe_path, recipes)
    binary_path = out / "binaries_before_held.npz"; np.savez_compressed(binary_path, **binaries)
    stage_hashes = {str(p): sha(p) for p in (raw_path, recipe_path, binary_path)}
    write_json(out / "recipes_complete_before_held.json", stage_hashes)
    # No model, threshold or weight changes beyond this point.
    yheld = read_labels(cfg["labels"], held); per_seed, comparisons = {}, []
    old = json.loads(Path(cfg["old_results"]).read_text())["per_outer_seed"]
    for seed in RECIPE["seeds"]:
        row = {}
        for arm in ARMS:
            key = f"o0_{arm}_seed{seed}"
            row[arm] = metrics(yheld, raw[key+"_raw"][len(cal):], binaries[key+"_binary"][len(cal):], recipes[key])
        row["old_kd40_reference"] = old[f"o0_seed{seed}"]["stack7_kd"]
        per_seed[str(seed)] = row
        comparisons.append({"seed": seed, "comparison": "last4-head", "score_delta": row["last4"]["score"]["score"]-row["head"]["score"]["score"],
                            "quality_points_delta": 10*(row["last4"]["score"]["quality_f1"]-row["head"]["score"]["quality_f1"]),
                            "defect_points_delta": 10*(row["last4"]["score"]["artefacts_f1"]-row["head"]["score"]["artefacts_f1"])})
    verify_pins(cfg, config_path, config_sha)
    for path, digest in stage_hashes.items():
        if sha(path) != digest: raise ValueError("staged output changed")
    if sha(live_path) != live_sha: raise ValueError("live descriptor cache changed")
    for item, path in images.items():
        if sha(path) != image_hashes[item]: raise ValueError("image changed: " + item)
    for record in records:
        if sha(record["checkpoint"]) != record["checkpoint_sha256"]: raise ValueError("checkpoint changed")
    write_json(out / "results.json", {"status": "completed", "fits": 4, "outer": 0, "held_rows": 3003,
               "per_seed": per_seed, "comparisons": comparisons, "training_runs": records, "columns": TARGET_COLUMNS,
               "cache_historical_descriptor_max_abs": drift, "cached_live_update_parity": parities,
               "config_sha256": config_sha, "source_sha256": sha(__file__), "stage_sha256": stage_hashes,
               "input_sha256": cfg["input_sha256"], "seconds": time.monotonic()-started,
               "precision_contract": training_precision_contract(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
               "limitations": ["Reused outer0 development, not untouched validation or cross-fold stability.",
                               "Teacher meta is in-sample on own outer dev; cal/held excluded from training.",
                               "Suffix adaptation changes joint clipping as well as descriptors.",
                               "Old CPU KD40 is only a reference; matched GPU head continuation is the causal contrast.",
                               "Producer reload probe covers16dev rows; all evaluation raw comes from loaded checkpoints, not full double replay."]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
