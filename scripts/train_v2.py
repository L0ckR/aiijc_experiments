from __future__ import annotations

import argparse, hashlib, json, random, sys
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
from src.data import flip_normalized_normal_maps
from src.data_v2 import MultiViewDatasetStrict as MultiViewDataset
from src.calibration_workflow_v2 import optimize_quality_blend_exact as optimize_quality_blend
from src.model import MultiViewNet
from src.paths import resolve_data_root, resolve_split_dir
from src.paths_v2 import build_file_index_strict as build_file_index
from src.training_contracts import microbatch_sizes, accumulation_weight, OptimizerUpdateAudit
from src.precision_contract import training_precision_contract, apply_precision_contract

from scripts.experiment_paths import model_path


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    apply_precision_contract(training_precision_contract())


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


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_manifest_sha256(image_index: dict[str, object]) -> str:
    """Pin image bytes as well as their ID mapping for continuation safety."""
    digest = hashlib.sha256()
    for item_id, path in sorted((str(key), Path(value)) for key, value in image_index.items()):
        digest.update(item_id.encode("utf-8") + b"\0")
        digest.update(sha256_file(path).encode("ascii") + b"\n")
    return digest.hexdigest()


def validate_args(args) -> None:
    if args.folds < 2 or args.epochs < 1 or args.batch_size < 1 or args.accumulation < 1:
        raise ValueError("--folds >=2, --epochs >=1, --batch-size >=1, and --accumulation >=1 are required")
    if args.image_size < 1 or not np.isfinite(args.lr) or args.lr <= 0 or args.workers < 0:
        raise ValueError("--image-size >=1, --lr >0, and --workers >=0 are required")
    if args.fold < -1 or args.fold >= args.folds:
        raise ValueError("--fold must be -1 or in [0, folds)")


def immutable_training_config(args, input_pins: dict[str, str]) -> dict:
    """The fields which must agree before a missing-fold continuation."""
    return {
        "schema": "train_v2_fixed_final_epoch_r02",
        "data": str(args.data), "backbone": args.backbone, "folds": int(args.folds),
        "epochs": int(args.epochs), "batch_size": int(args.batch_size), "image_size": int(args.image_size),
        "accumulation": int(args.accumulation), "lr": float(args.lr), "workers": int(args.workers),
        "normal_flip_mode": args.normal_flip_mode, "tta_mode": args.tta_mode,
        "base_seed": int(args.seed), "fold_seed_rule": "base_seed + fold",
        "checkpoint_selection": "fixed_final_epoch", "oof_inference": "final_epoch_only",
        "training_contract_version": 2, "precision_contract": training_precision_contract(),
        "input_sha256": input_pins,
    }


def fold_seed(base_seed: int, fold: int) -> int:
    return int(base_seed) + int(fold)


def ensure_output_contract(output: Path, config: dict, assignments: pd.DataFrame) -> None:
    """Create an immutable run root or verify an exact continuation contract."""
    config_path, folds_path = output / "training_config.json", output / "folds.csv"
    if not output.exists():
        output.mkdir(parents=True)
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        assignments.to_csv(folds_path, index=False)
        return
    if not output.is_dir() or not config_path.is_file() or not folds_path.is_file():
        raise FileExistsError("output must be a new directory or an initialized compatible train_v2 run")
    existing = json.loads(config_path.read_text(encoding="utf-8"))
    if existing != config:
        raise ValueError("existing output has an incompatible immutable training config")
    saved_folds = pd.read_csv(folds_path, dtype={"item_id": str})
    if not saved_folds.equals(assignments):
        raise ValueError("existing output has incompatible immutable fold assignments")


def existing_fold_oof(output: Path, fold: int, expected_ids: np.ndarray, base_seed: int, epochs: int) -> np.ndarray | None:
    """Load a complete continuation artifact; reject every partial/overwrite case."""
    checkpoint, oof_path, artifact_path = output / f"fold_{fold}.pt", output / f"oof_image_fold_{fold}.csv", output / f"fold_{fold}_artifacts.json"
    present = [checkpoint.exists(), oof_path.exists(), artifact_path.exists()]
    if not any(present):
        return None
    if not all(present):
        raise FileExistsError(f"fold {fold} has partial artifacts; use a new output directory")
    artifact = json.loads(artifact_path.read_text())
    if artifact.get("checkpoint_sha256") != sha256_file(checkpoint) or artifact.get("oof_sha256") != sha256_file(oof_path):
        raise ValueError(f"fold {fold} artifact hash mismatch")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("fold") != fold or saved.get("base_seed") != base_seed or saved.get("seed") != fold_seed(base_seed, fold):
        raise ValueError(f"fold {fold} checkpoint seed/fold metadata mismatch")
    if saved.get("epochs_completed") != epochs or saved.get("checkpoint_selection") != "fixed_final_epoch":
        raise ValueError(f"fold {fold} checkpoint is not the declared fixed final epoch")
    frame = pd.read_csv(oof_path, dtype={"item_id": str})
    columns = ["item_id", *[f"p_{target}" for target in TARGET_COLUMNS]]
    if frame.columns.tolist() != columns or frame.item_id.tolist() != expected_ids.tolist():
        raise ValueError(f"fold {fold} OOF artifact is incompatible with immutable validation IDs")
    probability = frame.iloc[:, 1:].to_numpy(np.float32)
    if probability.shape != (len(expected_ids), len(TARGET_COLUMNS)) or not np.isfinite(probability).all() or np.any(probability < 0) or np.any(probability > 1):
        raise ValueError(f"fold {fold} OOF artifact is invalid")
    return probability


def save_fold_artifact(output: Path, fold: int, checkpoint: Path, oof_path: Path) -> None:
    (output / f"fold_{fold}_artifacts.json").write_text(json.dumps({
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "oof": str(oof_path), "oof_sha256": sha256_file(oof_path),
    }, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--output", required=True,
                    help="new dated output directory; only compatible missing-fold continuation is allowed")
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
    args = ap.parse_args(); validate_args(args); seed_everything(args.seed)
    root, output = resolve_data_root(args.data), model_path(args.output)
    frame = read_target_csv(root / "train.csv")
    missing = set(["item_id", *TARGET_COLUMNS]) - set(frame.columns)
    if missing: raise ValueError(f"train.csv lacks columns: {sorted(missing)}")
    geometry_path = root / "train_features.csv"
    geometry = pd.read_csv(geometry_path, dtype={"item_id": str})
    image_index = build_file_index(resolve_split_dir(root, "train"), ".png")
    if set(frame.item_id) - set(image_index): raise FileNotFoundError("Some labeled items have no PNG")
    y = frame[TARGET_COLUMNS].to_numpy(np.int8); splitter = MultilabelStratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    assignments = np.full(len(frame), -1); splits = list(splitter.split(frame, y))
    for fold, (_, val_idx) in enumerate(splits): assignments[val_idx] = fold
    assignment_frame = pd.DataFrame({"item_id": frame.item_id, "fold": assignments})
    input_pins = {
        str(root / "train.csv"): sha256_file(root / "train.csv"), str(geometry_path): sha256_file(geometry_path),
        "train_png_manifest": image_manifest_sha256(image_index),
        "scripts/train_v2.py": sha256_file(Path(__file__)), "src/data_v2.py": sha256_file(Path("src/data_v2.py")),
        "src/paths_v2.py": sha256_file(Path("src/paths_v2.py")), "src/model.py": sha256_file(Path("src/model.py")),
    }
    for dependency in ('src/training_contracts.py', 'src/precision_contract.py', 'src/data.py',
                       'src/normal_reflection.py', 'src/reflection_protocol.py', 'src/config.py',
                       'src/label_schema.py', 'src/paths.py', 'src/calibration_workflow_v2.py',
                       'src/block_calibration_v2.py', 'src/calibration_thresholds.py', 'src/metrics.py'):
        input_pins[dependency] = sha256_file(Path(dependency))
    ensure_output_contract(output, immutable_training_config(args, input_pins), assignment_frame)
    oof = np.full_like(y, np.nan, dtype=np.float32); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, train={len(frame)}, labels={dict(zip(TARGET_COLUMNS, y.sum(0).tolist()))}")

    folds_to_train = range(args.folds) if args.fold < 0 else [args.fold]
    if args.fold < 0 and ((output / "oof_image.csv").exists() or (output / "calibration.json").exists()):
        raise FileExistsError("consolidated OOF artifacts already exist; use a new output directory")
    for fold in folds_to_train:
        train_idx, val_idx = splits[fold]
        restored = existing_fold_oof(output, fold, frame.iloc[val_idx].item_id.to_numpy(), args.seed, args.epochs)
        if restored is not None:
            if args.fold >= 0:
                raise FileExistsError(f"fold {fold} is already complete; no overwrite is allowed")
            oof[val_idx] = restored
            print(f"fold {fold} reused compatible final-epoch OOF")
            continue
        actual_seed = fold_seed(args.seed, fold); seed_everything(actual_seed)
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
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        update_audit = OptimizerUpdateAudit(); sizes = microbatch_sizes(len(train_ds), args.batch_size)
        checkpoint_path = output / f"fold_{fold}.pt"
        for epoch in range(args.epochs):
            model.train(); running = 0.0; optimizer.zero_grad(set_to_none=True)
            progress = tqdm(train_loader, desc=f"fold {fold} epoch {epoch + 1}/{args.epochs}")
            for step, batch in enumerate(progress):
                images = batch["images"].to(device, non_blocking=True); geom = batch["geometry"].to(device, non_blocking=True)
                target = batch["target"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = criterion(model(images, geom), target)
                if len(target) != sizes[step]: raise ValueError("Actual microbatch size differs from declared loader")
                scaler.scale(loss * accumulation_weight(step, sizes, args.accumulation)).backward(); running += loss.item()
                if (step + 1) % args.accumulation == 0 or step + 1 == len(train_loader):
                    scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                    before_scale=scaler.get_scale(); scaler.step(optimizer); scaler.update()
                    update_audit.record_scaler(before_scale,scaler.get_scale()); optimizer.zero_grad(set_to_none=True)
                progress.set_postfix(loss=f"{running / max(progress.n, 1):.4f}")
            update_audit.require_success(); scheduler.step()
            print(f"fold={fold} epoch={epoch + 1}/{args.epochs} loss={running / len(train_loader):.4f}")
        # The only saved state and the only OOF inference are from the declared
        # fixed final epoch.  Validation labels never choose an epoch/weight.
        torch.save({"model": model.state_dict(), "training_contract_version": 2, "precision_contract": training_precision_contract(), "optimizer_updates": update_audit.as_dict(), "backbone": args.backbone, "image_size": args.image_size,
                    "geometry_mean": mean, "geometry_std": std, "feature_names": train_ds.feature_names,
                    "columns": TARGET_COLUMNS, "fold": fold, "base_seed": args.seed, "seed": actual_seed,
                    "epochs_completed": args.epochs, "checkpoint_selection": "fixed_final_epoch",
                    "normal_flip_mode": args.normal_flip_mode, "oof_tta_mode": args.tta_mode}, checkpoint_path)
        fold_probability = infer(model, val_loader, device, tta=True, tta_mode=args.tta_mode)
        oof[val_idx] = fold_probability
        fold_oof = pd.DataFrame(fold_probability, columns=[f"p_{c}" for c in TARGET_COLUMNS])
        fold_oof.insert(0, "item_id", frame.iloc[val_idx].item_id.to_numpy())
        fold_oof_path = output / f"oof_image_fold_{fold}.csv"
        fold_oof.to_csv(fold_oof_path, index=False)
        save_fold_artifact(output, fold, checkpoint_path, fold_oof_path)
        print(f"fold {fold} final_epoch={args.epochs}")

    if args.fold < 0:
        if not np.isfinite(oof).all():
            raise ValueError("full OOF requires every fold's final-epoch artifact")
        oof_frame = pd.DataFrame(oof, columns=[f"p_{c}" for c in TARGET_COLUMNS]); oof_frame.insert(0, "item_id", frame.item_id)
        oof_frame.to_csv(output / "oof_image.csv", index=False)
        alpha, rule, thresholds, metrics = optimize_quality_blend(y, oof)
        calibration = {"quality_alpha": alpha, "quality_rule": rule,
                       "training_contract_version":2,"precision_contract":training_precision_contract(),
                       "image_tta_mode": args.tta_mode, "threshold_optimizer": "float64_v2",
                       "thresholds": dict(zip(TARGET_COLUMNS, thresholds.tolist())), "oof_metrics": metrics}
        calibration["status"] = "descriptive_oof_calibration_not_independent_validation"
        calibration["evaluation_note"] = "OOF calibration is descriptive and is not independent validation."
        (output / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        print("descriptive OOF calibration", calibration)


if __name__ == "__main__": main()
