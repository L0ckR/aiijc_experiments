"""Fixed CPU screen for label-free normal-diffusion response features."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "4")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from PIL import Image
from scipy.ndimage import binary_erosion
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend
from scripts.normal_diffusion_probe import diffusion_curve, TIMES


def sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ordered_ids(manifest_path: Path) -> list[str]:
    manifest = json.loads(manifest_path.read_text())
    ids = sum((manifest["parts"][part]["ids"] for part in ("train", "calibration", "screen")), [])
    if [len(manifest["parts"][part]["ids"]) for part in ("train", "calibration", "screen")] != [1553, 500, 1021]:
        raise ValueError("fixed split changed")
    if len(ids) != 3074 or len(ids) != len(set(ids)):
        raise ValueError("manifest IDs must be 3074 unique rows")
    return ids


def evaluate_probabilities(model: nn.Module, views: np.ndarray, geometry: np.ndarray, index: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return np.concatenate([
            model(torch.from_numpy(views[chunk]), torch.from_numpy(geometry[chunk])).sigmoid().numpy()
            for chunk in np.array_split(index, 25)
        ])


def qconf(target: np.ndarray, prediction: np.ndarray) -> dict[str, int]:
    return {"fp": int(((prediction == 1) & (target == 0)).sum()), "fn": int(((prediction == 0) & (target == 1)).sum()),
            "tp": int(((prediction == 1) & (target == 1)).sum()), "tn": int(((prediction == 0) & (target == 0)).sum())}


def f1_by_label(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {name: float(f1_score(target[:, position], prediction[:, position], zero_division=0))
            for position, name in enumerate(TARGET_COLUMNS)}


def load_auxiliary(cache: Path, ids: list[str]) -> tuple[dict[str, np.ndarray], dict]:
    values=[]
    for item in ids:
        with Image.open(cache / (item + ".png")) as image:
            w,h=image.size
            if w % 3 or h % 2: raise ValueError("normal-map sheet must be 3x2 tiled")
            row=[]
            for v in range(6):
                x,y=v%3,v//3
                rgb=np.asarray(image.crop((x*w//3,y*h//2,(x+1)*w//3,(y+1)*h//2)).resize((64,64),Image.Resampling.BILINEAR),np.float32)/255
                mask=binary_erosion(1-rgb.min(2)>.04,iterations=2); norm=rgb*2-1; norm/=np.maximum(np.linalg.norm(norm,axis=2,keepdims=True),1e-12)
                e=diffusion_curve(norm,mask); ratio=e[1:]/max(e[0],1e-12)
                if not np.isfinite(e).all() or not np.isfinite(ratio).all() or np.any(np.diff(e)>1e-12) or np.any(ratio<0) or np.any(ratio>1+1e-6): raise ValueError("invalid diffusion response")
                row.extend([mask.mean(),float(e[0]>1e-12),np.log1p(e[0]),*ratio])
        values.append(row)
    raw=np.asarray(values,np.float32); assert raw.shape==(3074,48) and np.isfinite(raw).all()
    cubes=raw.reshape(3074,6,8); raw_only=cubes.copy(); raw_only[:,:,3:]=0
    if not np.array_equal(raw_only[:,:,:3],cubes[:,:,:3]) or np.any(raw_only[:,:,3:]): raise AssertionError("raw-only channel identity")
    return {"zero_all":np.zeros_like(raw),"raw_only":raw_only.reshape(3074,48),"raw_plus_response":raw}, {"rows":3074,"shape":[3074,6,8],"labels_read":False,"times":TIMES}


def standardize_train_only(values: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    mean = values[train].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = values[train].std(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(scale, 1e-6)
    normalized = ((values - mean) / scale).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("nonfinite standardized auxiliary")
    return normalized, {"fit_rows": int(len(train)), "mean_abs": float(np.abs(mean).mean()), "scale_min": float(scale.min()), "scale_max": float(scale.max())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    output, models = Path(cfg["output"]), Path(cfg["models"])
    if (output / "results.json").exists() or models.exists():
        raise FileExistsError("fresh measured outputs required")
    started = time.monotonic()
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    ids = ordered_ids(Path(cfg["manifest"]))
    package = np.load(cfg["package"], allow_pickle=False)
    geometry = np.asarray(package["g"], dtype=np.float32)
    labels = np.asarray(package["y"], dtype=np.float32)
    if package["ids"].astype(str).tolist() != ids or geometry.shape != (3074, 766):
        raise ValueError("geometry package is not the fixed manifest")
    raw_labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id").loc[ids, TARGET_COLUMNS].to_numpy(np.float32)
    if not np.array_equal(labels, raw_labels):
        raise ValueError("package labels differ from raw labels")
    image_cache = Path(cfg["image_cache"])
    cached_ids = pd.read_csv(image_cache / "train_ids.csv", dtype={"item_id": str})["item_id"]
    image_position = pd.Index(cached_ids).get_indexer(ids)
    if not cached_ids.is_unique or np.any(image_position < 0):
        raise ValueError("SigLIP cache IDs fail manifest alignment")
    views = np.asarray(np.load(image_cache / "train.npy", mmap_mode="r")[image_position], dtype=np.float32)
    if views.shape != (3074, 6, 2304) or not np.isfinite(views).all():
        raise ValueError("wrong frozen SigLIP cache")
    train, calibration, screen = np.arange(1553), np.arange(1553, 2053), np.arange(2053, 3074)
    evaluate = np.r_[calibration, screen]
    auxiliaries, complete = load_auxiliary(Path(cfg["image_root"]), ids)
    response_cache = Path(cfg["response_cache"])
    if response_cache.exists(): raise FileExistsError("fresh diffusion cache required")
    response_cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(response_cache, auxiliaries["raw_plus_response"].reshape(3074, 6, 8))
    standardized, standardization = {}, {}
    for arm, values in auxiliaries.items():
        standardized[arm], standardization[arm] = standardize_train_only(values, train)
    standardization["zero_all"] = {"fit_rows": int(len(train)), "construction":"all zero 48-column branch"}
    np.savez_compressed(output / "response_standardization.npz", **{f"{arm}_mean": values[train].mean(0, dtype=np.float64).astype(np.float32) for arm, values in auxiliaries.items() if arm != "zero_all"}, **{f"{arm}_std": np.maximum(values[train].std(0, dtype=np.float64).astype(np.float32), 1e-6) for arm, values in auxiliaries.items() if arm != "zero_all"})
    if set(cfg["arms"]) != set(standardized): raise ValueError("wrong diffusion arms")
    positive = labels[train].sum(axis=0)
    pos_weight = torch.from_numpy(np.sqrt((len(train) - positive) / np.maximum(positive, 1)).clip(.75, 6))
    output.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True)
    source_hashes = {"config": sha256(args.config), "runner": sha256(__file__), "manifest": sha256(cfg["manifest"]),
                     "package": sha256(cfg["package"]), "labels": sha256(cfg["labels"]), "image_cache_ids": sha256(image_cache / "train_ids.csv"),
                     "diffusion_helper": sha256("scripts/normal_diffusion_probe.py"),
                     "head": sha256("src/frozen_view_head.py")}
    records, stored = [], {}
    for seed in cfg["seeds"]:
        order = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(seed)).numpy()]
        torch.manual_seed(seed)
        np.random.seed(seed)
        base = FrozenViewHead(2304, 814)
        initial = copy.deepcopy(base.state_dict())
        initial_hash = hashlib.sha256(b"".join(value.detach().numpy().tobytes() for value in initial.values())).hexdigest()
        for arm in cfg["arms"]:
            if time.monotonic() - started > cfg["deadline_seconds"]:
                raise TimeoutError("fixed CPU budget exceeded")
            augmented_geometry = np.concatenate([geometry, standardized[arm]], axis=1)
            model = FrozenViewHead(2304, 814)
            model.load_state_dict(initial)
            torch.manual_seed(seed)
            np.random.seed(seed)
            loader = DataLoader(TensorDataset(torch.from_numpy(views[order]), torch.from_numpy(augmented_geometry[order]), torch.from_numpy(labels[order])),
                                batch_size=64, shuffle=False, generator=torch.Generator().manual_seed(seed))
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 8)
            for _ in range(8):
                model.train()
                for batch_views, batch_geometry, batch_labels in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.binary_cross_entropy_with_logits(model(batch_views, batch_geometry), batch_labels, pos_weight=pos_weight)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                    optimizer.step()
                scheduler.step()
            probabilities = evaluate_probabilities(model, views, augmented_geometry, evaluate)
            alpha, rule, thresholds, calibration_metrics = optimize_quality_blend(labels[calibration], probabilities[:500])
            binary = enforce_quality_consistency(probabilities[500:], alpha, rule) >= thresholds
            metrics = competition_score(labels[screen], binary)
            checkpoint = models / f"{arm}_seed{seed}.pt"
            torch.save({"model": model.state_dict(), "seed": int(seed), "arm": arm, "initial_state_sha256": initial_hash,
                        "train_order": order, "standardization": standardization[arm], "config": cfg}, checkpoint)
            label_ap = {name: float(average_precision_score(labels[screen, position], probabilities[500:, position]))
                        for position, name in enumerate(TARGET_COLUMNS)}
            record = {"seed": int(seed), "arm": arm, "metrics": metrics,
                      "quality_ap": label_ap[TARGET_COLUMNS[-1]], "screen_label_ap": label_ap,
                      "quality_confusion": qconf(labels[screen, -1], binary[:, -1]), "screen_label_f1": f1_by_label(labels[screen], binary),
                      "calibration": {"method": "optimize_quality_blend", "alpha": float(alpha), "rule": rule, "thresholds": thresholds.tolist(),
                                      "metrics_reused_for_threshold_selection": calibration_metrics},
                      "invariants": {"same_initial_basehead_within_seed": True, "same_fixed_train_order_within_seed": True,
                                     "auxiliary_width": 48, "augmented_geometry_width": 814},
                      "standardization": standardization[arm], "model_sha256": sha256(checkpoint)}
            records.append(record)
            stored[f"{arm}_p_seed{seed}"] = probabilities
            stored[f"{arm}_binary_seed{seed}"] = binary.astype(np.uint8)
            np.savez_compressed(output / f"{arm}_seed{seed}.npz", ids=np.asarray(ids)[evaluate], labels=labels[evaluate], probabilities=probabilities,
                                screen_binary=binary.astype(np.uint8), alpha=alpha, rule=rule, thresholds=thresholds)
            (output / "partial_results.json").write_text(json.dumps({"status": "running_or_interrupted", "records": records, "elapsed_seconds": time.monotonic() - started}, indent=2) + "\n")
    comparisons = []
    by_key = {(record["seed"], record["arm"]): record for record in records}
    for arm, control_arm, comparison_role in (("raw_only", "zero_all", "raw_confounded_control"), ("raw_plus_response", "zero_all", "full_vs_zero"), ("raw_plus_response", "raw_only", "primary_response_vs_raw")):
        per_seed = []
        for seed in cfg["seeds"]:
            candidate, control = by_key[(seed, arm)], by_key[(seed, control_arm)]
            rng, bootstrap = np.random.default_rng(cfg["bootstrap_seed"] + seed), []
            for _ in range(cfg["bootstrap_draws"]):
                draw = rng.integers(0, len(screen), len(screen))
                bootstrap.append(competition_score(labels[screen][draw], stored[f"{arm}_binary_seed{seed}"][draw])["score"] - competition_score(labels[screen][draw], stored[f"{control_arm}_binary_seed{seed}"][draw])["score"])
            per_seed.append({"seed": int(seed), "score_delta_vs_control": candidate["metrics"]["score"] - control["metrics"]["score"],
                             "quality_f1_delta_vs_control": candidate["metrics"]["quality_f1"] - control["metrics"]["quality_f1"],
                             "artefacts_f1_delta_vs_control": candidate["metrics"]["artefacts_f1"] - control["metrics"]["artefacts_f1"],
                             "quality_ap_delta_vs_control": candidate["quality_ap"] - control["quality_ap"],
                             "per_label_f1_delta_vs_control": {name: candidate["screen_label_f1"][name] - control["screen_label_f1"][name] for name in TARGET_COLUMNS},
                             "per_label_ap_delta_vs_control": {name: candidate["screen_label_ap"][name] - control["screen_label_ap"][name] for name in TARGET_COLUMNS},
                             "paired_screen_bootstrap95": np.quantile(bootstrap, [.025, .975]).tolist()})
        comparisons.append({"arm": arm, "against": control_arm, "comparison_role": comparison_role, "per_seed": per_seed})
    np.savez_compressed(output / "predictions.npz", ids=np.asarray(ids)[evaluate], labels=labels[evaluate], **stored)
    result = {"status": "completed", "protocol": "Frozen SigLIP2304 plus geometry766+48 diffusion response. Fixed8 epochs/B64; train-only standardization; calibration500 only; screen descriptive.",
              "rows": {"train": 1553, "calibration": 500, "screen": 1021}, "records": records, "comparisons": comparisons,
              "auxiliary_cache_metadata": complete, "source_sha256": source_hashes, "elapsed_seconds": time.monotonic() - started}
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
