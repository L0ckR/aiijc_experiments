"""Fixed CPU screen protocol for frozen DINO patch-normality features."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import copy
import hashlib
import json
import platform
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.dino_patch_normality import FEATURE_NAMES
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


ARMS = ("zero", "global_reference", "patch")


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class AuxiliaryQuality(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = torch.nn.Sequential(torch.nn.Linear(width, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
        torch.nn.init.zeros_(self.layers[-1].weight)
        torch.nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        return self.layers(features)


def weighted_bce(logits, target, pos_weight, label_weights):
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none")
    return (loss.mean(0) * label_weights).sum()


def predict(model, auxiliary, views, geometry, features):
    model.eval()
    auxiliary.eval()
    chunks = []
    with torch.inference_mode():
        for ix in np.array_split(np.arange(len(views)), 32):
            chunks.append((model(views[ix], geometry[ix]) + auxiliary(features[ix])).sigmoid().numpy())
    return np.concatenate(chunks, axis=0)[:, 0]


def predict_defects(model, views, geometry):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for ix in np.array_split(np.arange(len(views)), 32):
            chunks.append(model(views[ix], geometry[ix]).sigmoid().numpy())
    return np.concatenate(chunks, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out, models = Path(cfg["output"]), Path(cfg["models"])
    extraction = out / "extraction_results.json"
    if not extraction.exists():
        raise FileNotFoundError("Extraction is incomplete: extraction_results.json is required before training")
    if (out / "screen_results.json").exists() or models.exists():
        raise FileExistsError("Fresh screen output and model directory required")
    models.mkdir(parents=True)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    log = (out / "train.log").open("x")

    def record(event, **values):
        row = {"event": event, "seconds": time.monotonic() - started, **values}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

    manifest = json.loads(Path(cfg["manifest"]).read_text())
    expected_ids = np.asarray(sum([manifest["parts"][part]["ids"] for part in ("train", "calibration", "screen")], []), dtype=str)
    sizes = [len(manifest["parts"][part]["ids"]) for part in ("train", "calibration", "screen")]
    if sizes != [1553, 500, 1021] or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Fixed manifest partition contract failed")
    data = np.load(cfg["package"], allow_pickle=False)
    package_ids = data["ids"].astype(str)
    geometry, labels = np.asarray(data["g"], np.float32), np.asarray(data["y"], np.float32)
    if not np.array_equal(package_ids, expected_ids) or geometry.shape[0] != 3074 or labels.shape != (3074, 11):
        raise ValueError("Package must provide exact manifest order, geometry, and 11 labels")
    if not {"geometry_mean", "geometry_std", "geometry_median", "geometry_columns"}.issubset(data.files):
        raise ValueError("Package geometry normalization provenance is incomplete")
    if not np.isfinite(geometry).all():
        raise ValueError("Package geometry is nonfinite")
    source_labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    if not np.array_equal(labels, source_labels.loc[package_ids, TARGET_COLUMNS].to_numpy(np.float32)):
        raise ValueError("Package labels differ from frozen source labels")
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")["fold"]
    if not (folds.loc[package_ids[:1553]] == 2).all() or not (folds.loc[package_ids[1553:]] == 1).all():
        raise ValueError("Manifest fold contract failed")

    patch = np.load(out / "patch_features.npz", allow_pickle=False)
    if not {"ids", "features", "feature_names"}.issubset(patch.files):
        raise ValueError("Patch cache lacks IDs/features/feature names")
    if not np.array_equal(patch["ids"].astype(str), package_ids):
        raise ValueError("Patch cache IDs differ from exact package order")
    feature = np.asarray(patch["features"], np.float32)
    names = patch["feature_names"].astype(str).tolist()
    if feature.shape != (3074, 121) or names != FEATURE_NAMES or not np.isfinite(feature).all():
        raise ValueError("Unexpected patch feature schema")
    mean, std = feature[:1553].mean(0), feature[:1553].std(0).clip(1e-6)
    feature = np.clip((feature - mean) / std, -10, 10).astype(np.float32)
    arm_feature = {
        "zero": np.zeros_like(feature),
        "global_reference": np.column_stack([np.zeros((len(feature), 117), np.float32), feature[:, -4:]]),
        "patch": feature,
    }
    cache_ids = pd.read_csv(Path(cfg["global_cache"]) / "train_ids.csv", dtype={"item_id": str}).item_id.to_numpy(str)
    position = pd.Index(cache_ids).get_indexer(package_ids)
    raw = np.load(Path(cfg["global_cache"]) / "train.npy", mmap_mode="r")
    if (position < 0).any() or raw.shape != (len(cache_ids), 6, 1536):
        raise ValueError("Frozen DINO cache alignment/shape failed")
    views = np.asarray(raw[position], np.float32)
    if not np.isfinite(views).all():
        raise ValueError("Frozen DINO views are nonfinite")
    train, calibration, screen = np.arange(1553), np.arange(1553, 2053), np.arange(2053, 3074)
    tx, tg = torch.from_numpy(views), torch.from_numpy(geometry)
    ty = torch.from_numpy(labels)
    defect_target, quality_target = ty[train, :10], ty[train, 10:]
    defect_positive = defect_target.sum(0)
    defect_pos_weight = ((len(train) - defect_positive) / defect_positive.clamp_min(1)).sqrt()
    defect_label_weights = .5 * defect_positive / defect_positive.sum().clamp_min(1)
    quality_positive = quality_target.sum(0)
    quality_pos_weight = ((len(train) - quality_positive) / quality_positive.clamp_min(1)).sqrt()
    probability, binary, calibrations, run_rows = {}, {}, {}, []
    all_features = {arm: torch.from_numpy(values) for arm, values in arm_feature.items()}

    for seed in cfg["seeds"]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        defects = FrozenViewHead(views.shape[-1], geometry.shape[1], targets=10)
        defect_optimizer = torch.optim.AdamW(defects.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        defect_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(defect_optimizer, cfg["epochs"])
        for epoch in range(cfg["epochs"]):
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed * 100 + epoch))
            loss_values = []
            defects.train()
            for start in range(0, len(order), cfg["batch_size"]):
                ix = train[order[start:start + cfg["batch_size"]].numpy()]
                defect_optimizer.zero_grad(set_to_none=True)
                loss = weighted_bce(defects(tx[ix], tg[ix]), ty[ix, :10], defect_pos_weight, defect_label_weights)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite defect loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(defects.parameters(), 5)
                defect_optimizer.step()
                loss_values.append(float(loss.detach()))
            defect_scheduler.step()
            record("defect_epoch", seed=seed, epoch=epoch + 1, loss=float(np.mean(loss_values)))
        defect_probability = predict_defects(defects, tx[np.r_[calibration, screen]], tg[np.r_[calibration, screen]])
        torch.save({"state_dict": defects.state_dict(), "seed": seed, "targets": TARGET_COLUMNS[:10], "geometry_package": cfg["package"]}, models / f"defects_s{seed}.pt")

        torch.manual_seed(seed)
        initial_head = FrozenViewHead(views.shape[-1], geometry.shape[1], targets=1)
        initial_aux = AuxiliaryQuality(feature.shape[1])
        quality_models = {arm: (copy.deepcopy(initial_head), copy.deepcopy(initial_aux)) for arm in ARMS}
        quality_optimizers = {arm: torch.optim.AdamW(list(head.parameters()) + list(aux.parameters()), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
                              for arm, (head, aux) in quality_models.items()}
        quality_schedulers = {arm: torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"]) for arm, optimizer in quality_optimizers.items()}
        for epoch in range(cfg["epochs"]):
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed * 100 + epoch))
            epoch_loss = {arm: [] for arm in ARMS}
            for start in range(0, len(order), cfg["batch_size"]):
                ix = train[order[start:start + cfg["batch_size"]].numpy()]
                rng_before = torch.random.get_rng_state()
                rng_after = None
                for arm in ARMS:
                    torch.random.set_rng_state(rng_before)
                    head, aux = quality_models[arm]
                    optimizer = quality_optimizers[arm]
                    head.train(); aux.train(); optimizer.zero_grad(set_to_none=True)
                    logits = head(tx[ix], tg[ix]) + aux(all_features[arm][ix])
                    loss = .5 * torch.nn.functional.binary_cross_entropy_with_logits(logits, ty[ix, 10:], pos_weight=quality_pos_weight)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite {arm} quality loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(head.parameters()) + list(aux.parameters()), 5)
                    optimizer.step()
                    epoch_loss[arm].append(float(loss.detach()))
                    if rng_after is None:
                        rng_after = torch.random.get_rng_state()
                torch.random.set_rng_state(rng_after)
            for arm in ARMS:
                quality_schedulers[arm].step()
                record("quality_epoch", seed=seed, arm=arm, epoch=epoch + 1, loss=float(np.mean(epoch_loss[arm])))
        for arm, (head, aux) in quality_models.items():
            q_probability = predict(head, aux, tx[np.r_[calibration, screen]], tg[np.r_[calibration, screen]], all_features[arm][np.r_[calibration, screen]])
            combined = np.column_stack([defect_probability, q_probability]).astype(np.float32)
            alpha, rule, thresholds, calibration_metrics = optimize_quality_blend(labels[calibration], combined[:len(calibration)])
            predicted = enforce_quality_consistency(combined[len(calibration):], alpha, rule) >= thresholds
            key = f"{arm}_s{seed}"
            probability[key], binary[key] = combined, predicted.astype(np.int8)
            calibrations[key] = {"quality_alpha": alpha, "quality_rule": rule, "thresholds": thresholds.tolist(), "calibration_metrics": calibration_metrics}
            quality_truth, quality_pred = labels[screen, 10].astype(np.int8), predicted[:, 10].astype(np.int8)
            tn, fp, fn, tp = confusion_matrix(quality_truth, quality_pred, labels=[0, 1]).ravel()
            metrics = competition_score(labels[screen], predicted)
            row = {"arm": arm, "seed": seed, "metrics": metrics,
                   "quality_ap": float(average_precision_score(quality_truth, combined[len(calibration):, 10])),
                   "quality_auc": float(roc_auc_score(quality_truth, combined[len(calibration):, 10])),
                   "quality_confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}
            run_rows.append(row)
            np.savez_compressed(out / f"{key}_screen.npz", ids=package_ids[np.r_[calibration, screen]], probabilities=combined,
                                binary_predictions=predicted.astype(np.int8), labels=labels[np.r_[calibration, screen]], feature_names=np.asarray(names))
            torch.save({"head": head.state_dict(), "auxiliary": aux.state_dict(), "seed": seed, "arm": arm,
                        "auxiliary_features": names if arm == "patch" else names[-4:] if arm == "global_reference" else [],
                        "geometry_package": cfg["package"]}, models / f"quality_{key}.pt")
            record("screen_arm", **row)
    for seed in cfg["seeds"]:
        reference = calibrations[f"zero_s{seed}"]["thresholds"][:-1]
        for arm in ("global_reference", "patch"):
            if not np.array_equal(reference, calibrations[f"{arm}_s{seed}"]["thresholds"][:-1]):
                raise AssertionError("Defect thresholds must be identical across quality arms")

    changes = []
    comparisons = {}
    rng = np.random.default_rng(2026)
    for candidate, baseline in (("patch", "global_reference"), ("patch", "zero")):
        delta, bootstrap = [], []
        for seed in cfg["seeds"]:
            old, new = binary[f"{baseline}_s{seed}"][:, 10], binary[f"{candidate}_s{seed}"][:, 10]
            truth = labels[screen, 10].astype(np.int8)
            delta.append(10 * (f1_score(truth, new, zero_division=0) - f1_score(truth, old, zero_division=0)))
            for ix, old_value, new_value, target in zip(package_ids[screen], old, new, truth):
                if old_value != new_value:
                    status = "corrected" if new_value == target else "introduced" if old_value == target else "swapped_error"
                    changes.append({"comparison": f"{candidate}_vs_{baseline}", "seed": seed, "item_id": ix, "quality": int(target), "baseline_prediction": int(old_value), "candidate_prediction": int(new_value), "status": status})
        for _ in range(1000):
            ix = rng.integers(0, len(screen), len(screen))
            bootstrap.append(float(np.mean([10 * (f1_score(labels[screen][ix, 10], binary[f"{candidate}_s{seed}"][ix, 10], zero_division=0) - f1_score(labels[screen][ix, 10], binary[f"{baseline}_s{seed}"][ix, 10], zero_division=0)) for seed in cfg["seeds"]])))
        comparisons[f"{candidate}_vs_{baseline}"] = {"quality_f1_times10_seed_deltas": delta, "quality_f1_times10_mean_delta": float(np.mean(delta)), "paired_bootstrap95": np.quantile(bootstrap, [.025, .975]).tolist(), "bootstrap_replicates": 1000, "bootstrap_seed": 2026}
    pd.DataFrame(changes).to_csv(out / "quality_error_changes.csv", index=False)
    source_paths = [Path(args.config), Path(cfg["manifest"]), Path(cfg["package"]), Path(cfg["labels"]), Path(cfg["folds"]),
                    Path(cfg["global_cache"]) / "train.npy", Path(cfg["global_cache"]) / "train_ids.csv", out / "patch_features.npz", extraction, Path(__file__), Path("src/dino_patch_normality.py"), Path("src/frozen_view_head.py"), Path("src/metrics.py")]
    result = {"status": "completed", "runs": run_rows, "calibrations": calibrations, "comparisons": comparisons,
              "checks": {"manifest_sizes": sizes, "package_ids_exact_manifest_order": True, "patch_ids_exact_package_order": True,
                         "patch_feature_shape": list(feature.shape), "patch_feature_names_exact": True, "geometry_normalization_from_package": True,
                         "defect_probabilities_common_per_seed": True, "defect_thresholds_identical_across_quality_arms": True},
              "protocol": {"defect_head": "FrozenViewHead targets=10; support-weighted .5 BCE and sqrt positive weights", "quality_head": "FrozenViewHead targets=1 plus 121->32->1 auxiliary MLP with zero-initialized last layer; quality BCE multiplied by .5 and sqrt positive weight", "arms": {"zero": "all 121 standardized auxiliary features zero", "global_reference": "only last four standardized global-reference features", "patch": "all 121 standardized features"}, "epochs": cfg["epochs"], "seeds": cfg["seeds"], "calibration": "optimize_quality_blend on calibration500 only", "screen": "fixed1021, no epoch/arm selection"},
              "source_sha256": {str(path): digest(path) for path in source_paths},
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__, "sklearn": sklearn.__version__},
              "cpu_threads": 3, "gpu": False, "seconds": time.monotonic() - started,
              "note": "Paired fixed-protocol screen diagnostic. The screen is reused development data; no leaderboard or generalization claim is supported."}
    (out / "screen_results.json").write_text(json.dumps(result, indent=2) + "\n")
    record("complete", screen_results="screen_results.json")
    log.close()


if __name__ == "__main__":
    main()
