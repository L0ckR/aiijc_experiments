from __future__ import annotations

import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.config import TARGET_COLUMNS
from src.metrics import optimize_quality_blend
from src.paths import resolve_data_root
from scripts.experiment_paths import model_default, model_path


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", default="data"); p.add_argument("--models", default=model_default("models")); args = p.parse_args()
    root, models = resolve_data_root(args.data), model_path(args.models)
    labels = pd.read_csv(root / "train.csv", dtype={"item_id": str})
    paths = sorted(models.glob("oof_image_fold_*.csv"))
    if not paths: raise FileNotFoundError("No oof_image_fold_*.csv files")
    oof = pd.concat([pd.read_csv(path, dtype={"item_id": str}) for path in paths], ignore_index=True)
    if len(oof) != len(labels) or not oof.item_id.is_unique or set(oof.item_id) != set(labels.item_id):
        raise RuntimeError(f"OOF coverage is incomplete: {len(oof)}/{len(labels)}")
    oof = labels[["item_id"]].merge(oof, on="item_id", validate="one_to_one")
    oof.to_csv(models / "oof_image.csv", index=False)
    y, probability = labels[TARGET_COLUMNS].to_numpy(), oof[[f"p_{c}" for c in TARGET_COLUMNS]].to_numpy()
    alpha, rule, thresholds, metrics = optimize_quality_blend(y, probability)
    config = {"quality_alpha": alpha, "quality_rule": rule,
              "thresholds": dict(zip(TARGET_COLUMNS, thresholds.tolist())), "oof_metrics": metrics}
    (models / "calibration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(config)


if __name__ == "__main__": main()
