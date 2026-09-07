"""Fixed CPU quality adaptation with train-only matched vs random pairs.

Frozen visual descriptors; the visual encoder is never updated. Ten defect
decisions are copied from the exact historical selected SigLIP checkpoint.
"""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "2"
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score, enforce_quality_consistency, optimize_thresholds


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pair_loss(good, bad):
    return F.softplus(bad - good).mean()


def predict(model, x, g):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(x[i:i+64], g[i:i+64]).sigmoid()
                          for i in range(0, len(x), 64)]).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg["output"])
    if (out / "results.json").exists():
        raise FileExistsError("Fresh experiment output required")
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    package = np.load(cfg["package"], allow_pickle=False)
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    ids = np.asarray(sum([manifest["parts"][k]["ids"] for k in
                          ("train", "calibration", "screen")], []), str)
    if not np.array_equal(ids, package["ids"].astype(str)) or len(ids) != 3074:
        raise ValueError("Fixed package / manifest mismatch")
    y = package["y"].astype(np.float32)
    g = torch.from_numpy(package["g"].astype(np.float32))
    cache = Path(cfg["cache"])
    cache_ids = pd.read_csv(cache / "train_ids.csv", dtype={"item_id": str}).item_id
    positions = pd.Index(cache_ids).get_indexer(ids)
    if not cache_ids.is_unique or np.any(positions < 0):
        raise ValueError("Feature ID contract")
    x = torch.from_numpy(np.asarray(np.load(cache / "train.npy", mmap_mode="r")[positions], np.float32))
    if tuple(x.shape) != (3074, 6, 2304) or not torch.isfinite(x).all():
        raise ValueError("Frozen descriptor contract")
    pairs = np.load(cfg["pairs"], allow_pickle=False)
    if not np.array_equal(pairs["train_ids"].astype(str), ids[:1553]):
        raise ValueError("Pair resource must use only this exact training population")
    negatives = pairs["negative_index"].astype(np.int64)
    good_by_arm = {"bce_only": pairs["semantic_good_index"].astype(np.int64),
                   "random_pairs": pairs["random_good_index"].astype(np.int64),
                   "semantic_pairs": pairs["semantic_good_index"].astype(np.int64)}
    count = y[:1553, :10].sum(1)
    if np.any(negatives < 0) or np.any(negatives >= 1553) or len(negatives) == 0:
        raise ValueError("Negative pair indices must be nonempty training indices")
    if not np.all((count[negatives] == 1) & ((y[negatives, 3] == 1) | (y[negatives, 9] == 1))):
        raise ValueError("Negatives must be sole lowpoly or sole simple")
    for indices in good_by_arm.values():
        if indices.shape != negatives.shape or np.any(indices < 0) or np.any(indices >= 1553) or not np.all(y[indices, 10] == 1):
            raise ValueError("Good pair anchors must be training positives")
    sources = [args.config, __file__, cfg["package"], cfg["manifest"], cfg["pairs"],
               "src/frozen_view_head.py", "src/metrics.py", str(cache / "train_ids.csv"), str(cache / "train.npy")]
    sources += list(cfg["checkpoints"].values()) + list(cfg["selected_predictions"].values())
    source_hashes = {p: sha(p) for p in sources}
    qtargets = torch.from_numpy(y[:, 10])
    positives = float(y[:1553, 10].sum())
    pos_weight = torch.tensor(np.clip(np.sqrt((1553-positives)/positives), .75, 6), dtype=torch.float32)
    records, baselines, probabilities, binaries, orders = [], [], {}, {}, {}
    model_dir = Path(cfg["models"])
    model_dir.mkdir(parents=True, exist_ok=False)
    for seed in cfg["seeds"]:
        torch.manual_seed(seed)
        saved = torch.load(cfg["checkpoints"][str(seed)], map_location="cpu", weights_only=False)
        model = FrozenViewHead(2304, 766)
        model.load_state_dict(saved["model"])
        warm = copy.deepcopy(model.state_dict())
        p0 = predict(model, x, g)
        selected = np.load(cfg["selected_predictions"][str(seed)], allow_pickle=False)
        oldp = selected["probabilities"]
        if oldp.shape != p0.shape:
            raise ValueError("Expected selected raw probabilities for all 3074 rows")
        delta = float(np.max(np.abs(p0-oldp)))
        if delta > 1e-6:
            raise ValueError(f"Historical warm raw replay failed: {delta}")
        alpha, rule, thresholds = float(selected["alpha"]), str(selected["rule"].item()), selected["thresholds"]
        base = (enforce_quality_consistency(oldp[2053:], alpha, rule) >= thresholds).astype(np.int8)
        replay = (enforce_quality_consistency(p0[2053:], alpha, rule) >= thresholds).astype(np.int8)
        if not np.array_equal(base, replay):
            raise ValueError("Historical selected binary replay failed")
        baseline_metrics = competition_score(y[2053:], base)
        direct_threshold = float(optimize_thresholds(y[1553:2053, 10:11], p0[1553:2053, 10:11])[0])
        direct_base = base.copy()
        direct_base[:, 10] = p0[2053:, 10] >= direct_threshold
        direct_metrics = competition_score(y[2053:], direct_base)
        baselines.append({"seed": seed, "metrics": baseline_metrics, "direct_quality_metrics": direct_metrics,
                          "direct_quality_threshold": direct_threshold,
                          "quality_ap": float(average_precision_score(y[2053:, 10], oldp[2053:, 10])), "replay_max_abs": delta})
        probabilities[f"warm_seed{seed}"] = p0[1553:]
        binaries[f"warm_seed{seed}"] = base
        binaries[f"warm_direct_seed{seed}"] = direct_base
        # Orders and sampled pair indices are fixed before any arm is trained.
        rng = np.random.default_rng(seed)
        schedule = []
        for epoch in range(cfg["epochs"]):
            permutation = rng.permutation(1553)
            schedule.append([(permutation[i:i+64], rng.integers(0, len(negatives), cfg["pairs_per_step"]))
                             for i in range(0, 1553, 64)])
        orders[str(seed)] = [{"epoch": e, "batches": [{"training_indices": t.tolist(), "pair_indices": p.tolist()} for t, p in batches]}
                             for e, batches in enumerate(schedule)]
        for arm in cfg["arms"]:
            model.load_state_dict(warm)
            torch.manual_seed(seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"])
            history = []
            for epoch, batches in enumerate(schedule):
                model.train()
                losses = []
                for original, pair_indices in batches:
                    good = good_by_arm[arm][pair_indices]
                    bad = negatives[pair_indices]
                    indices = np.concatenate([original, good, bad])
                    logits = model(x[indices], g[indices])[:, 10]
                    qloss = F.binary_cross_entropy_with_logits(logits[:len(original)], qtargets[original], pos_weight=pos_weight)
                    ranking = pair_loss(logits[len(original):len(original)+len(good)], logits[-len(bad):])
                    coefficient = 0. if arm == "bce_only" else cfg["pair_coefficient"]
                    loss = qloss + coefficient * ranking
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                    optimizer.step()
                    losses.append([float(qloss.detach()), float(ranking.detach())])
                scheduler.step()
                history.append({"epoch": epoch+1, "mean_bce": float(np.mean(losses, axis=0)[0]), "mean_pair_loss": float(np.mean(losses, axis=0)[1])})
            p = predict(model, x[1553:], g[1553:])
            threshold = float(optimize_thresholds(y[1553:2053, 10:11], p[:500, 10:11])[0])
            binary = base.copy()
            binary[:, 10] = p[500:, 10] >= threshold
            if not np.array_equal(binary[:, :10], base[:, :10]):
                raise ValueError("Fixed defect outputs changed")
            metrics = competition_score(y[2053:], binary)
            qdelta = 10*(f1_score(y[2053:, 10], binary[:, 10])-f1_score(y[2053:, 10], base[:, 10]))
            if abs(qdelta-(metrics["score"]-baseline_metrics["score"])) > 1e-10:
                raise ValueError("Quality score decomposition failed")
            key = f"{arm}_seed{seed}"
            probabilities[key], binaries[key] = p, binary
            torch.save({"model": model.state_dict(), "config": cfg, "seed": seed, "arm": arm}, model_dir / f"{key}.pt")
            records.append({"arm": arm, "seed": seed, "metrics": metrics, "delta_vs_warm": metrics["score"]-baseline_metrics["score"],
                            "delta_vs_warm_direct": metrics["score"]-direct_metrics["score"],
                            "quality_ap": float(average_precision_score(y[2053:, 10], p[500:, 10])), "quality_threshold": threshold,
                            "defects_exact": True, "history": history, "artifact_key": key})
            print(json.dumps({k: v for k, v in records[-1].items() if k != "history"}), flush=True)
    contrasts = []
    for seed in cfg["seeds"]:
        rows = {r["arm"]: r for r in records if r["seed"] == seed}
        for control in ("bce_only", "random_pairs"):
            contrasts.append({"seed": seed, "comparison": "semantic_pairs_minus_"+control,
                              "delta_score": rows["semantic_pairs"]["metrics"]["score"]-rows[control]["metrics"]["score"],
                              "delta_quality_ap": rows["semantic_pairs"]["quality_ap"]-rows[control]["quality_ap"]})
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", item_id=ids[1553:], **probabilities)
    np.savez_compressed(out / "binaries.npz", item_id=ids[2053:], **binaries)
    (out / "train_order.json").write_text(json.dumps(orders)+"\n")
    result = {"complete": True, "baselines": baselines, "records": records, "contrasts": contrasts,
              "seconds": time.monotonic()-started, "source_sha256": source_hashes,
              "limitations": ["Frozen descriptors; no visual encoder adaptation.", "Reused development screen and previously selected warm checkpoints.",
                              "Training samples pairs uniformly over selected negatives; repeated good anchors have unequal exposure, measured in the resource.",
                              "Defect decisions are fixed; candidate quality uses direct calibration500 threshold, historical warm uses its original reconciliation."]}
    (out / "results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
