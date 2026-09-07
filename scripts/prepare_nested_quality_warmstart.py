"""Prepare a fold-1-safe fixed final-epoch frozen SigLIP warmstart on CPU."""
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
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.tabular_pipeline import FeatureCleaner, assemble, cleaned_geometry


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out, model_dir = Path(cfg["output"]), Path(cfg["model_dir"])
    checkpoint = model_dir / "fold_1.pt"
    if (out / "warmstart_results.json").exists() or checkpoint.exists():
        raise FileExistsError("Fresh warmstart report and checkpoint required")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    began, started = datetime.now(timezone.utc).isoformat(), time.monotonic()
    ids = pd.read_csv(Path(cfg["cache"]) / "train_ids.csv", dtype={"item_id": str}).item_id
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")["fold"]
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    train = np.flatnonzero(folds.loc[ids].to_numpy() != cfg["held_fold"])
    held = np.flatnonzero(folds.loc[ids].to_numpy() == cfg["held_fold"])
    if len(train) != 5999 or len(held) != 2965:
        raise ValueError("Expected current fold1 outer split: train5999 / held2965")
    frame, _, _ = assemble(Path("data/AIC_data"), "train")
    selected = json.loads(Path(cfg["selection"]).read_text())["columns"]
    frame = cleaned_geometry(frame).loc[ids]
    cleaner = FeatureCleaner().fit(frame.iloc[train][selected])
    frame = cleaner.transform(frame)
    median = frame.iloc[train].median().fillna(0)
    geometry = frame.fillna(median).to_numpy(np.float32)
    mean, std = geometry[train].mean(0), geometry[train].std(0).clip(1e-6)
    geometry = np.clip((geometry - mean) / std, -10, 10).astype(np.float32)
    raw = np.load(Path(cfg["cache"]) / "train.npy", mmap_mode="r")
    if raw.shape != (len(ids), 6, 2304):
        raise ValueError("Unexpected frozen SigLIP cache shape")
    views = np.asarray(raw, np.float32)
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.float32)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    model = FrozenViewHead(2304, geometry.shape[1], targets=11)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"])
    target = torch.from_numpy(y[train])
    pos_weight = ((len(train) - target.sum(0)) / target.sum(0).clamp_min(1)).sqrt().clamp(.75, 6)
    loader = DataLoader(TensorDataset(torch.from_numpy(views[train]), torch.from_numpy(geometry[train]), target), batch_size=cfg["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(cfg["seed"]))
    log, losses = (out / "warmstart_train.log").open("x"), []
    for epoch in range(cfg["epochs"]):
        model.train(); values = []
        for xb, gb, label in loader:
            optimizer.zero_grad(set_to_none=True)
            element = torch.nn.functional.binary_cross_entropy_with_logits(model(xb, gb), label, pos_weight=pos_weight, reduction="none")
            loss = (element * (torch.ones(11) / 11)).sum(1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite warmstart loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True); optimizer.step()
            values.append(float(loss.detach()))
        scheduler.step()
        row = {"epoch": epoch + 1, "loss": float(np.mean(values)), "seconds": time.monotonic() - started}
        losses.append(row); log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
    model_dir.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "image_dim": 2304, "geometry_dim": geometry.shape[1], "stat_columns": cleaner.columns,
                "stat_median": median.to_numpy(), "stat_mean": mean, "stat_std": std, "fold": cfg["held_fold"], "seed": cfg["seed"],
                "cache": cfg["cache"], "head_type": "attention", "no_geometry_layernorm": False,
                "note": "Fixed 40-epoch all11 BCE CPU warmstart on outer-train folds0/2 only. No held fold1 evaluation, checkpoint selection, calibration, or metrics."}, checkpoint)
    result = {"status": "completed", "created_at": began, "completed_at": datetime.now(timezone.utc).isoformat(), "checkpoint": str(checkpoint),
              "protocol": {"held_fold": cfg["held_fold"], "train_rows": len(train), "held_rows_excluded": len(held), "seed": cfg["seed"], "epochs": cfg["epochs"], "loss": "uniform 1/11 all11 BCE", "positive_weight": "sqrt clamped [0.75,6]", "batch_size": cfg["batch_size"], "learning_rate": cfg["learning_rate"], "weight_decay": cfg["weight_decay"], "final_epoch_only": True},
              "geometry": {"columns": len(cleaner.columns), "fit_rows_only": True, "median": "fit outer-train", "mean_std": "fit outer-train"}, "loss_history": losses,
              "checks": {"held_fold1_used_for_fit": False, "held_fold1_evaluated": False, "checkpoint_selection": "none", "gpu": False},
              "source_sha256": {str(path): digest(path) for path in [Path(args.config), Path(cfg["cache"]) / "train.npy", Path(cfg["cache"]) / "train_ids.csv", Path(cfg["labels"]), Path(cfg["folds"]), Path(cfg["selection"]), Path(__file__), Path("src/frozen_view_head.py"), Path("src/tabular_pipeline.py")]},
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__}, "cpu_threads": 3, "gpu": False, "seconds": time.monotonic() - started,
              "note": "Prepared fixed warmstart only; no validation metric is recorded or implied."}
    (out / "warmstart_results.json").write_text(json.dumps(result, indent=2) + "\n")
    log.close()


if __name__ == "__main__":
    main()
