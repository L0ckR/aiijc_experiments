"""Matched frozen DINO heads: duplicate normal views versus localized edge overlays."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch import nn

from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score, enforce_quality_consistency


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids_sha(ids):
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def state_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_completion(marker, cache, ids):
    shapes = {"normal_features": [3074, 6, 2048], "overlay_features": [3074, 6, 2048], "edge_scalar": [3074, 72]}
    if (marker.get("status") != "completed" or marker.get("rows") != 3074
            or marker.get("shapes") != shapes or marker.get("ids_sha256") != ids_sha(ids)
            or marker.get("labels_read") is not False):
        raise ValueError("Incomplete or incompatible feature completion marker")
    for name in ["ids.csv", "normal_features.npy", "overlay_features.npy", "edge_scalar.npy"]:
        if marker.get("files_sha256", {}).get(name) != sha(cache / name):
            raise ValueError("Completion marker file hash mismatch: " + name)


def standardize_train_only(values, train):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite edge summaries")
    mean = values[train].mean(0, dtype=np.float64)
    std = np.maximum(values[train].std(0, dtype=np.float64), 1e-6)
    return np.clip((values - mean) / std, -10, 10).astype("f4"), mean, std


def paired_views(normals, overlays, arm):
    if normals.shape != overlays.shape or normals.ndim != 3 or normals.shape[1] != 6:
        raise ValueError("Need paired six-view descriptors with identical shape")
    if arm not in {"normal_duplicate", "localized_overlay"}:
        raise ValueError("Unknown comparison arm")
    return np.concatenate([normals, normals if arm == "normal_duplicate" else overlays], axis=1)


def infer(model, views, geometry, indices):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([
            model(torch.from_numpy(views[ix]), torch.from_numpy(geometry[ix])).sigmoid().numpy()
            for ix in np.array_split(indices, max(1, (len(indices) + 127) // 128))
        ])


def per_label(y, binary, raw):
    support = y[:, :10].sum()
    return {
        name: {
            "f1": float(f1_score(y[:, j], binary[:, j], zero_division=0)),
            "ap_raw": float(average_precision_score(y[:, j], raw[:, j])),
            "support": int(y[:, j].sum()),
            "score_contribution": float(
                10 * f1_score(y[:, j], binary[:, j], zero_division=0)
                * (1 if j == 10 else y[:, j].sum() / support)
            ),
        }
        for j, name in enumerate(TARGET_COLUMNS)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config.get("seeds") != [42, 43] or type(config.get("threads")) is not int or config["threads"] <= 0:
        raise ValueError("Require preregistered unique seeds [42,43] and positive integer threads")
    out, models = Path(config["output"]), Path(config["models"])
    if models.exists() or (out / "results.json").exists() or (out / "partial_results.json").exists():
        raise FileExistsError("Fresh output/model paths required")
    cache = Path(config["feature_cache"])
    required = {str(cache / n) for n in ["complete.json", "ids.csv", "normal_features.npy", "overlay_features.npy", "edge_scalar.npy"]}
    required.update(config[k] for k in ["manifest", "geometry_package", "labels"])
    pins = config["input_sha256"]
    if not required.issubset(pins):
        raise ValueError("Missing required input pins")
    for path, expected in pins.items():
        if sha(path) != expected:
            raise ValueError("Pinned source changed: " + path)
    manifest = json.loads(Path(config["manifest"]).read_text())
    parts = [manifest["parts"][name]["ids"] for name in ["train", "calibration", "screen"]]
    if list(map(len, parts)) != [1553, 500, 1021]:
        raise ValueError("Unexpected screen split")
    ids = sum(parts, [])
    if len(set(ids)) != 3074 or pd.read_csv(cache / "ids.csv").item_id.astype(str).tolist() != ids:
        raise ValueError("Cache/split ID alignment mismatch")
    validate_completion(json.loads((cache / "complete.json").read_text()), cache, ids)
    normal = np.load(cache / "normal_features.npy").astype("f4")
    overlay = np.load(cache / "overlay_features.npy").astype("f4")
    scalar = np.load(cache / "edge_scalar.npy").astype("f4")
    if normal.shape != (3074, 6, 2048) or overlay.shape != normal.shape or scalar.shape != (3074, 72):
        raise ValueError("Unexpected DINO-L/edge-summary cache shapes")
    if not np.isfinite(normal).all() or not np.isfinite(overlay).all():
        raise ValueError("Nonfinite descriptors")
    with np.load(config["geometry_package"], allow_pickle=False) as package:
        geometry, y = package["g"].astype("f4"), package["y"].astype("f4")
        if package["ids"].astype(str).tolist() != ids or geometry.shape != (3074, 766):
            raise ValueError("Pinned geometry package mismatch")
    canonical = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id").loc[ids, TARGET_COLUMNS].to_numpy("f4")
    if (not np.array_equal(y, canonical) or y.shape != (3074, 11)
            or not np.isfinite(y).all() or not np.isin(y, [0, 1]).all()
            or not np.isfinite(geometry).all()):
        raise ValueError("Canonical targets/geometry mismatch")
    train, cal, screen = np.arange(1553), np.arange(1553, 2053), np.arange(2053, 3074)
    extra, mean, std = standardize_train_only(scalar, train)
    geometry = np.concatenate([geometry, extra], axis=1)
    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True)
    np.savez_compressed(out / "edge_scaler.npz", mean=mean, std=std, fit_ids=np.asarray(parts[0]), clip=np.asarray([-10., 10.]))
    lineage = {"train_ids_sha256": ids_sha(parts[0]), "cal_ids_sha256": ids_sha(parts[1]),
               "screen_ids_sha256": ids_sha(parts[2]), "edge_scaler_sha256": sha(out / "edge_scaler.npz")}
    support = y[train].sum(0)
    pos_weight = torch.from_numpy(np.sqrt((len(train) - support) / np.maximum(support, 1)).clip(.75, 6))
    torch.set_num_threads(config["threads"])
    saved, records = {}, []
    start = time.monotonic()
    for seed in config["seeds"]:
        torch.manual_seed(seed)
        initial = copy.deepcopy(FrozenViewHead(2048, 838, width=256).state_dict())
        order = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(seed)).numpy()]
        for arm in ["normal_duplicate", "localized_overlay"]:
            views = paired_views(normal, overlay, arm)
            model = FrozenViewHead(2048, 838, width=256)
            model.load_state_dict(initial)
            torch.manual_seed(seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 8)
            losses = []
            updates = 0
            for epoch in range(8):
                model.train()
                total = 0.
                for begin in range(0, len(order), 64):
                    ix = order[begin:begin + 64]
                    logits = model(torch.from_numpy(views[ix]), torch.from_numpy(geometry[ix]))
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(y[ix]), pos_weight=pos_weight)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    updates += 1
                    total += float(loss.detach()) * len(ix)
                scheduler.step()
                losses.append(total / len(train))
            # Fixed final epoch: calibration labels never choose an epoch/checkpoint.
            probabilities = infer(model, views, geometry, np.r_[cal, screen])
            recipe = fit_block_calibration_v2(y[cal], probabilities[:500], probabilities[:500, :10])
            binary = apply_block_calibration_v2(probabilities[500:], probabilities[500:, :10], recipe)
            checkpoint = models / f"{arm}_seed{seed}.pt"
            if updates != 200:
                raise AssertionError("Fixed recipe must make 200 optimizer updates")
            torch.save({"model": model.state_dict(), "initial_state": initial, "seed": seed, "arm": arm,
                        "epoch": 8, "train_ids": parts[0], "config": config, "lineage": lineage,
                        "initial_state_sha256": state_sha(initial), "optimizer_updates": updates}, checkpoint)
            # Check actual serialized weights, not only the in-memory model.
            replay_model = FrozenViewHead(2048, 838, width=256)
            replay_model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
            replay = infer(replay_model, views, geometry, np.r_[cal, screen])
            if not np.array_equal(replay, probabilities):
                raise AssertionError("Saved model replay differs")
            metrics = competition_score(y[screen], binary)
            adjusted_quality = enforce_quality_consistency(
                probabilities[500:].astype(np.float64), recipe["quality"]["alpha"], recipe["quality"]["rule"]
            )[:, -1]
            record = {"seed": seed, "arm": arm, "metrics": metrics, "per_label": per_label(y[screen], binary, probabilities[500:]),
                      "calibration": recipe, "fixed_final_epoch": 8, "train_losses": losses,
                      "quality_ap_reconciled": float(average_precision_score(y[screen, -1], adjusted_quality)),
                      "checkpoint": str(checkpoint), "checkpoint_sha256": sha(checkpoint), "saved_model_max_abs_delta": 0.,
                      "initial_state_sha256": state_sha(initial), "optimizer_updates": updates, "lineage": lineage}
            records.append(record)
            saved[f"{arm}_p_cal_{seed}"] = probabilities[:500]
            saved[f"{arm}_p_screen_{seed}"] = probabilities[500:]
            saved[f"{arm}_b_screen_{seed}"] = binary.astype("u1")
            (out / "partial_results.json").write_text(json.dumps({"records": records}, indent=2) + "\n")
            print(json.dumps({"seed": seed, "arm": arm, "score": metrics["score"], "seconds": time.monotonic() - start}), flush=True)
    np.savez_compressed(out / "predictions.npz", cal_ids=np.asarray(parts[1]), screen_ids=np.asarray(parts[2]),
                        cal_labels=y[cal], screen_labels=y[screen], **saved)
    paired = []
    for seed in config["seeds"]:
        control, candidate = [next(r for r in records if r["seed"] == seed and r["arm"] == arm)
                              for arm in ["normal_duplicate", "localized_overlay"]]
        paired.append({"seed": seed, "score_delta": candidate["metrics"]["score"] - control["metrics"]["score"],
                       "quality_f1_delta": candidate["metrics"]["quality_f1"] - control["metrics"]["quality_f1"],
                       "defect_f1_delta": candidate["metrics"]["artefacts_f1"] - control["metrics"]["artefacts_f1"]})
    result = {"status": "completed", "records": records, "paired": paired, "seconds": time.monotonic() - start,
              "config_sha256": sha(args.config), "source_sha256": sha(__file__), "protocol": config["protocol"],
              "limitations": ["Reused screen1021 and two seeds; not external validation or proof of LB improvement.",
                              "Both arms use regenerated native renders; baseline differs from production stack7."]}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
