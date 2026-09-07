from __future__ import annotations

import argparse, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.label_schema import read_target_csv
from src.config import TARGET_COLUMNS
from src.data import MultiViewDataset, flip_normalized_normal_maps
from src.metrics import competition_score
from src.calibration_thresholds import optimize_f1_thresholds as optimize_thresholds
from src.calibration_workflow_v2 import optimize_quality_blend_exact as optimize_quality_blend
from src.model import MultiViewNet
from src.paths import build_file_index, resolve_data_root, resolve_split_dir
from scripts.experiment_paths import model_default, model_path


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


def loader(dataset, batch_size, workers, shuffle=False, seed=42):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def infer(model, data_loader, device, tta=False, tta_mode='legacy'):
    model.eval(); predictions = []
    for batch in data_loader:
        images, geometry = batch["images"].to(device, non_blocking=True), batch["geometry"].to(device, non_blocking=True)
        logits = model(images, geometry)
        if tta and tta_mode != 'none':
            logits = (logits + model(flip_normalized_normal_maps(images, tta_mode), geometry)) / 2
        predictions.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(predictions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--output", default=model_default("models"))
    ap.add_argument("--backbone", default="convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--folds", type=int, default=3); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4); ap.add_argument("--image-size", type=int, default=320)
    ap.add_argument("--accumulation", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument('--normal-flip-mode', choices=('foreground', 'none', 'legacy'), default='foreground')
    ap.add_argument('--tta-mode', choices=('foreground', 'none', 'legacy'), default='foreground',
                    help='Reflection used for final OOF and its calibration')
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--fold", type=int, default=-1,
                    help="Train only this fold; -1 trains all and creates OOF calibration")
    args = ap.parse_args(); seed_everything(args.seed)
    root, output = resolve_data_root(args.data), model_path(args.output); output.mkdir(parents=True, exist_ok=True)
    (output / "training_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    frame = read_target_csv(root / "train.csv")
    missing = set(["item_id", *TARGET_COLUMNS]) - set(frame.columns)
    if missing: raise ValueError(f"train.csv lacks columns: {sorted(missing)}")
    geometry = pd.read_csv(root / "train_features.csv", dtype={"item_id": str})
    image_index = build_file_index(resolve_split_dir(root, "train"), ".png")
    if set(frame.item_id) - set(image_index): raise FileNotFoundError("Some labeled items have no PNG")
    y = frame[TARGET_COLUMNS].to_numpy(np.int8); splitter = MultilabelStratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    assignments = np.full(len(frame), -1); splits = list(splitter.split(frame, y))
    for fold, (_, val_idx) in enumerate(splits): assignments[val_idx] = fold
    pd.DataFrame({"item_id": frame.item_id, "fold": assignments}).to_csv(output / "folds.csv", index=False)
    oof = np.full_like(y, np.nan, dtype=np.float32); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, train={len(frame)}, labels={dict(zip(TARGET_COLUMNS, y.sum(0).tolist()))}")

    folds_to_train = range(args.folds) if args.fold < 0 else [args.fold]
    for fold in folds_to_train:
        train_idx, val_idx = splits[fold]; seed_everything(args.seed + fold)
        train_ds = MultiViewDataset(frame.iloc[train_idx], image_index, geometry, args.image_size,
                                    train=True, normal_flip_mode=args.normal_flip_mode)
        val_ds = MultiViewDataset(frame.iloc[val_idx], image_index, geometry, args.image_size, train=False)
        mean, std = train_ds.geometry.mean(0), train_ds.geometry.std(0).clip(1e-6)
        train_ds.geometry = (train_ds.geometry - mean) / std; val_ds.geometry = (val_ds.geometry - mean) / std
        train_loader = loader(train_ds, args.batch_size, args.workers, True, args.seed + fold)
        val_loader = loader(val_ds, args.batch_size * 2, args.workers, False)
        model = MultiViewNet(len(train_ds.feature_names), len(TARGET_COLUMNS), args.backbone, pretrained=True).to(device, memory_format=torch.channels_last)
        groups = [{"params": model.backbone.parameters(), "lr": args.lr * .2},
                  {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone.")], "lr": args.lr}]
        optimizer = torch.optim.AdamW(groups, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        positives = y[train_idx].sum(0).astype(float)
        pos_weight = torch.tensor(np.sqrt((len(train_idx) - positives) / np.maximum(positives, 1)), dtype=torch.float32, device=device).clamp(.75, 6)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda"); best_score = -1
        checkpoint_path = output / f"fold_{fold}.pt"
        for epoch in range(args.epochs):
            model.train(); running = 0.0; optimizer.zero_grad(set_to_none=True)
            progress = tqdm(train_loader, desc=f"fold {fold} epoch {epoch + 1}/{args.epochs}")
            for step, batch in enumerate(progress):
                images = batch["images"].to(device, non_blocking=True); geom = batch["geometry"].to(device, non_blocking=True)
                target = batch["target"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = criterion(model(images, geom), target)
                scaler.scale(loss / args.accumulation).backward(); running += loss.item()
                if (step + 1) % args.accumulation == 0 or step + 1 == len(train_loader):
                    scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                progress.set_postfix(loss=f"{running / max(progress.n, 1):.4f}")
            scheduler.step(); probability = infer(model, val_loader, device)
            threshold = optimize_thresholds(y[val_idx], probability)
            metrics = competition_score(y[val_idx], probability >= threshold)
            print(f"fold={fold} epoch={epoch + 1} loss={running / len(train_loader):.4f} metrics={metrics}")
            if metrics["score"] > best_score:
                best_score = metrics["score"]
                torch.save({"model": model.state_dict(), "backbone": args.backbone, "image_size": args.image_size,
                            "geometry_mean": mean, "geometry_std": std, "feature_names": train_ds.feature_names,
                            "columns": TARGET_COLUMNS, "fold": fold, "seed": args.seed, "val_score": metrics,
                            "normal_flip_mode": args.normal_flip_mode, "oof_tta_mode": args.tta_mode}, checkpoint_path)
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False); model.load_state_dict(saved["model"])
        fold_probability = infer(model, val_loader, device, tta=True, tta_mode=args.tta_mode)
        oof[val_idx] = fold_probability
        fold_oof = pd.DataFrame(fold_probability, columns=[f"p_{c}" for c in TARGET_COLUMNS])
        fold_oof.insert(0, "item_id", frame.iloc[val_idx].item_id.to_numpy())
        fold_oof.to_csv(output / f"oof_image_fold_{fold}.csv", index=False)
        print(f"fold {fold} best={best_score:.5f}")

    if args.fold < 0:
        oof_frame = pd.DataFrame(oof, columns=[f"p_{c}" for c in TARGET_COLUMNS]); oof_frame.insert(0, "item_id", frame.item_id)
        oof_frame.to_csv(output / "oof_image.csv", index=False)
        alpha, rule, thresholds, metrics = optimize_quality_blend(y, oof)
        calibration = {"quality_alpha": alpha, "quality_rule": rule,
                       "image_tta_mode": args.tta_mode, "threshold_optimizer": "float64_v2",
                       "thresholds": dict(zip(TARGET_COLUMNS, thresholds.tolist())), "oof_metrics": metrics}
        (output / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        print("OOF", calibration)


if __name__ == "__main__": main()
