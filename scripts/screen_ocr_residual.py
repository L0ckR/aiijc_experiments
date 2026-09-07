"""Matched frozen-head screen for four real OCR aggregate features."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend
from scripts.screen_textness_morphology import MorphologyHead, metric_label_weights


def model_hash(model: nn.Module) -> str:
    return hashlib.sha256(b"".join(x.detach().numpy().tobytes() for x in model.parameters())).hexdigest()


def main() -> None:
    output = Path("experiments/siglip/reports/20260907_ocr_residual_screen_r01")
    models = Path("experiments/siglip/models/20260907_ocr_residual_screen_r01")
    if (output / "results.json").exists():
        raise FileExistsError("Fresh result path required")
    models.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    package = np.load("reports/single19_sam_package/data.npz")
    ids, geometry, labels = package["ids"].astype(str), package["g"], package["y"]
    cache = np.load(output / "ocr_features.npz")
    if not np.array_equal(ids, cache["ids"].astype(str)) or cache["raw"].shape != (3074, 4):
        raise ValueError("OCR cache does not match fixed split")
    train, calibration, screen = np.arange(1553), np.arange(1553, 2053), np.arange(2053, 3074)
    views_cache = Path("data/siglip2_so400m384")
    positions = pd.Index(pd.read_csv(views_cache / "train_ids.csv").item_id).get_indexer(ids)
    views = np.array(np.load(views_cache / "train.npy", mmap_mode="r")[positions], dtype=np.float32)
    raw = cache["raw"].astype(np.float32)
    mean, std = raw[train].mean(0), np.maximum(raw[train].std(0), 1e-5)
    features = np.clip((raw - mean) / std, -8, 8).astype(np.float32)
    y_train = torch.from_numpy(labels[train])
    pos_weight = ((len(train) - y_train.sum(0)) / y_train.sum(0).clamp_min(1)).sqrt().clamp(.75, 6)
    label_weight = metric_label_weights(y_train)
    config = {"arms": ["zero", "ocr"], "seeds": [42, 43], "epochs": 8, "feature_names": cache["feature_names"].astype(str).tolist(), "split": "train1553/cal500/screen1021", "advance": "mean score delta >=.15, positive both, quality AP nondecreasing"}
    (output / "screen_config.json").write_text(json.dumps(config, indent=2) + "\n")
    results = []
    for seed in config["seeds"]:
        for arm in config["arms"]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = MorphologyHead(2304, geometry.shape[1], 4)
            initial = model_hash(model)
            auxiliary = features if arm == "ocr" else np.zeros_like(features)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 8)
            loader = DataLoader(TensorDataset(torch.from_numpy(views[train]), torch.from_numpy(geometry[train]), torch.from_numpy(auxiliary[train]), y_train), batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
            for _ in range(8):
                model.train()
                for x, g, f, target in loader:
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x, g, f)
                    loss = (nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none") * label_weight).sum(1).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                    optimizer.step()
                scheduler.step()
            model.eval()
            with torch.inference_mode():
                probabilities = np.concatenate([model(torch.from_numpy(views[ix]), torch.from_numpy(geometry[ix]), torch.from_numpy(auxiliary[ix])).sigmoid().numpy() for ix in np.array_split(np.r_[calibration, screen], 25)])
            alpha, rule, thresholds, _ = optimize_quality_blend(labels[calibration], probabilities[:500])
            binary = enforce_quality_consistency(probabilities[500:], alpha, rule) >= thresholds
            metrics = competition_score(labels[screen], binary)
            ap = {name: float(average_precision_score(labels[screen, j], probabilities[500:, j])) for j, name in enumerate(TARGET_COLUMNS)}
            results.append({"arm": arm, "seed": seed, "metrics": metrics, "ap": ap, "initial_sha256": initial})
            np.savez_compressed(output / f"{arm}_{seed}.npz", ids=ids[1553:], labels=labels[1553:], probabilities=probabilities, alpha=alpha, rule=rule, thresholds=thresholds)
            torch.save({"model": model.state_dict(), "feature_mean": mean, "feature_std": std, "alpha": alpha, "rule": rule, "thresholds": thresholds}, models / f"{arm}_{seed}.pt")
            print(json.dumps({"arm": arm, "seed": seed, "score": metrics["score"], "seconds": time.monotonic() - started}), flush=True)
    lookup = {(x["arm"], x["seed"]): x for x in results}
    for seed in config["seeds"]:
        if lookup["zero", seed]["initial_sha256"] != lookup["ocr", seed]["initial_sha256"]:
            raise AssertionError("matched arms must share initial weights")
    delta = [lookup["ocr", seed]["metrics"]["score"] - lookup["zero", seed]["metrics"]["score"] for seed in config["seeds"]]
    quality_ap_delta = [lookup["ocr", seed]["ap"]["OUTPUT:quality"] - lookup["zero", seed]["ap"]["OUTPUT:quality"] for seed in config["seeds"]]
    decision = {"seed_deltas": delta, "mean_delta": float(np.mean(delta)), "quality_ap_deltas": quality_ap_delta, "advance": bool(np.mean(delta) >= .15 and min(delta) > 0 and min(quality_ap_delta) >= 0), "seconds": time.monotonic() - started}
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
