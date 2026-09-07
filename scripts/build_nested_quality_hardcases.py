"""Build fold-1-safe quality hardcase weights from nested frozen SigLIP teachers."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, f1_score
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.frozen_view_head import FrozenViewHead
from src.tabular_pipeline import FeatureCleaner, assemble, cleaned_geometry


QUALITY = "OUTPUT:quality"


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def fit_geometry(ids, fit_ids, selection):
    frame, _, _ = assemble(Path("data/AIC_data"), "train")
    frame = cleaned_geometry(frame).loc[ids]
    cleaner = FeatureCleaner().fit(frame.loc[fit_ids, selection])
    frame = cleaner.transform(frame)
    median = frame.loc[fit_ids].median().fillna(0)
    values = frame.fillna(median).to_numpy(np.float32)
    mean, std = values[np.isin(ids, fit_ids)].mean(0), values[np.isin(ids, fit_ids)].std(0).clip(1e-6)
    return np.clip((values - mean) / std, -10, 10).astype(np.float32), {
        "columns": np.asarray(cleaner.columns), "median": median.to_numpy(np.float32), "mean": mean.astype(np.float32), "std": std.astype(np.float32)
    }


def threshold_fixed_on_training(y, p):
    order = np.argsort(-p, kind="stable")
    truth, scores = y[order].astype(np.int64), p[order]
    tp, fp, positives = np.cumsum(truth), np.cumsum(1 - truth), truth.sum()
    f1 = 2 * tp / np.maximum(2 * tp + fp + positives - tp, 1)
    candidates = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    best = candidates[np.argmax(f1[candidates])]
    next_score = scores[best + 1] if best + 1 < len(scores) else -1e-6
    return float(np.clip((scores[best] + next_score) / 2, .001, .999))


def infer(model, views, geometry):
    model.eval()
    out = []
    with torch.inference_mode():
        for indices in np.array_split(np.arange(len(views)), 32):
            out.append(model(views[indices], geometry[indices]).sigmoid().numpy()[:, 0])
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    output = Path(cfg["output"])
    if (output / "results.json").exists():
        raise FileExistsError("Fresh result required")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    began = timestamp()
    started = time.monotonic()
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    cache = Path(cfg["cache"])
    ids = pd.read_csv(cache / "train_ids.csv", dtype={"item_id": str}).item_id.to_numpy(str)
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")["fold"]
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    if not pd.Index(ids).is_unique or not folds.index.is_unique or not labels.index.is_unique or set(ids) != set(folds.index) or set(ids) != set(labels.index):
        raise ValueError("Full unique ID alignment is required")
    outer = int(cfg["outer_held_fold"])
    nonouter_mask = folds.loc[ids].to_numpy() != outer
    nonouter_ids = ids[nonouter_mask]
    if set(nonouter_ids) & set(manifest["parts"]["calibration"]["ids"] + manifest["parts"]["screen"]["ids"]):
        raise ValueError("Outer fold1 rows entered nested mining")
    raw = np.load(cache / "train.npy", mmap_mode="r")
    if raw.shape != (len(ids), 6, 2304):
        raise ValueError("Unexpected frozen SigLIP cache shape")
    view = np.asarray(raw, np.float32)
    y = labels.loc[ids, QUALITY].to_numpy(np.float32)
    selection = json.loads(Path(cfg["selection"]).read_text())["columns"]
    prediction = np.full(len(ids), np.nan, np.float32)
    records, teacher_sources = [], []
    for fit_fold, score_fold in ((0, 2), (2, 0)):
        fit_mask, score_mask = folds.loc[ids].to_numpy() == fit_fold, folds.loc[ids].to_numpy() == score_fold
        fit_ids, score_ids = ids[fit_mask], ids[score_mask]
        if fit_mask.sum() == 0 or score_mask.sum() == 0 or outer in set(folds.loc[np.r_[fit_ids, score_ids]]):
            raise ValueError("Nested fit/score fold contract failed")
        geometry, norm = fit_geometry(ids, fit_ids, selection)
        tx, tg, ty = torch.from_numpy(view), torch.from_numpy(geometry), torch.from_numpy(y[:, None])
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        model = FrozenViewHead(view.shape[-1], geometry.shape[1], targets=1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"])
        pos_weight = ((fit_mask.sum() - ty[fit_mask].sum(0)) / ty[fit_mask].sum(0).clamp_min(1)).sqrt()
        loader = DataLoader(TensorDataset(tx[fit_mask], tg[fit_mask], ty[fit_mask]), batch_size=cfg["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(cfg["seed"]))
        history = []
        for epoch in range(cfg["epochs"]):
            model.train(); losses = []
            for xb, gb, target in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xb, gb), target, pos_weight=pos_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite teacher quality loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                optimizer.step(); losses.append(float(loss.detach()))
            scheduler.step()
            history.append(float(np.mean(losses)))
        fit_probability = infer(model, tx[fit_mask], tg[fit_mask])
        score_probability = infer(model, tx[score_mask], tg[score_mask])
        prediction[score_mask] = score_probability
        threshold = threshold_fixed_on_training(y[fit_mask], fit_probability)
        row = {"fit_fold": fit_fold, "score_fold": score_fold, "fit_rows": int(fit_mask.sum()), "score_rows": int(score_mask.sum()),
               "fit_quality_positive": int(y[fit_mask].sum()), "score_quality_positive": int(y[score_mask].sum()),
               "final_epoch_loss": history[-1], "training_fixed_threshold": threshold,
               "score_quality_ap": float(average_precision_score(y[score_mask], score_probability)),
               "score_quality_f1": float(f1_score(y[score_mask], score_probability >= threshold, zero_division=0))}
        records.append(row)
        prefix = f"teacher_fit{fit_fold}_score{score_fold}"
        np.savez_compressed(output / f"{prefix}_ids.npz", train_ids=fit_ids, score_ids=score_ids, fit_probability=fit_probability,
                            score_probability=score_probability, **norm)
        torch.save({"state_dict": model.state_dict(), "fit_fold": fit_fold, "score_fold": score_fold, "seed": cfg["seed"],
                    "train_ids": fit_ids, "geometry_columns": norm["columns"], "geometry_median": norm["median"], "geometry_mean": norm["mean"],
                    "geometry_std": norm["std"], "training_fixed_threshold": threshold}, output / f"{prefix}.pt")
        teacher_sources.append({"fit_fold": fit_fold, "score_fold": score_fold, "checkpoint": f"{prefix}.pt", "ids_and_norm_stats": f"{prefix}_ids.npz"})
        print(json.dumps({"teacher": prefix, **row}), flush=True)
    if np.isfinite(prediction[~nonouter_mask]).any() or not np.isfinite(prediction[nonouter_mask]).all():
        raise ValueError("Every nonouter row must receive exactly one teacher prediction; outer rows none")
    score = prediction[nonouter_mask]
    target = y[nonouter_mask].astype(np.int8)
    selected = np.zeros(len(score), bool)
    selection_rows = []
    for value, fraction, direction, label in ((1, cfg["good_fraction"], "lowest", "good"), (0, cfg["bad_fraction"], "highest", "bad")):
        cls = np.flatnonzero(target == value)
        count = int(np.ceil(len(cls) * fraction))
        ordered = cls[np.argsort(score[cls] if direction == "lowest" else -score[cls], kind="stable")]
        selected[ordered[:count]] = True
        selection_rows.append({"class": label, "quality_value": value, "rows": int(len(cls)), "fraction": fraction, "selected_rows": count, "ranking": direction})
    raw_weight = np.where(selected, cfg["selected_multiplier"], 1.).astype(np.float32)
    weight = raw_weight.copy()
    class_weights = {}
    for value, label in ((1, "good"), (0, "bad")):
        mask = target == value
        normalization = float(raw_weight[mask].mean())
        weight[mask] /= normalization
        class_weights[label] = {"raw_mean": normalization, "normalized_mean": float(weight[mask].mean()),
                                "selected_weight": float(cfg["selected_multiplier"] / normalization), "other_weight": float(1 / normalization)}
    table = pd.DataFrame({"item_id": nonouter_ids, "p_quality_inner_oof": score, "quality_loss_weight": weight, "selected": selected})
    table.to_csv(output / "quality_sample_weights.csv", index=False)
    result = {"status": "completed", "created_at": began, "completed_at": timestamp(), "outer_held_fold": outer,
              "rows": int(len(table)), "teacher_protocol": {"cache": cfg["cache"], "targets": [QUALITY], "teachers": teacher_sources,
                  "seed": cfg["seed"], "epochs": cfg["epochs"], "learning_rate": cfg["learning_rate"], "weight_decay": cfg["weight_decay"], "batch_size": cfg["batch_size"], "loss": "quality BCE with sqrt positive weight; final epoch only"},
              "checks": {"outer_rows_predicted": int(np.isfinite(prediction[~nonouter_mask]).sum()), "nonouter_rows_predicted_once": int(np.isfinite(prediction[nonouter_mask]).sum()),
                         "csv_rows_only_nonouter": bool(set(table.item_id) == set(nonouter_ids)), "fold1_labels_not_used_in_teachers": True, "gpu": False},
              "selection": {"good": {"fraction": cfg["good_fraction"], "ranking": "lowest OOF quality probability"}, "bad": {"fraction": cfg["bad_fraction"], "ranking": "highest OOF quality probability"},
                            "selected_multiplier": cfg["selected_multiplier"], "class_normalized_weights": class_weights, "counts": selection_rows},
              "descriptive_inner_oof": {"quality_ap": float(average_precision_score(target, score)), "quality_f1_at_0_5": float(f1_score(target, score >= .5, zero_division=0)), "note": "Teacher predictions are nested relative to outer fold1, but this is mining evidence rather than a student-model gain estimate."},
              "teacher_results": records, "source_sha256": {str(path): digest(path) for path in [Path(args.config), Path(cfg["manifest"]), Path(cfg["cache"]) / "train.npy", Path(cfg["cache"]) / "train_ids.csv", Path(cfg["labels"]), Path(cfg["folds"]), Path(cfg["selection"]), Path(__file__), Path("src/frozen_view_head.py"), Path("src/tabular_pipeline.py")]},
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__, "sklearn": sklearn.__version__}, "cpu_threads": 3, "gpu": False, "seconds": time.monotonic() - started,
              "note": "Hard denotes tail-ranked nested-teacher probability within the true quality class, not confirmed teacher error. No fold1 row is teacher-fitted, teacher-scored, or mined."}
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"rows": result["rows"], "descriptive_inner_oof": result["descriptive_inner_oof"], "selection": selection_rows}), flush=True)


if __name__ == "__main__":
    main()
