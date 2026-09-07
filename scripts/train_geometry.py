from __future__ import annotations

import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from src.label_schema import read_target_csv
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, optimize_quality_blend
from src.paths import resolve_data_root
from scripts.experiment_paths import model_default, model_path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--output", default=model_default("models"))
    ap.add_argument("--folds", type=int, default=3); ap.add_argument("--iterations", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--task-type", choices=("CPU", "GPU"), default="CPU")
    ap.add_argument("--extra-features", help="Optional suffix, e.g. topology loads train_topology.csv")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-metric", choices=("F1", "Logloss"), default="F1")
    args = ap.parse_args(); root, output = resolve_data_root(args.data), model_path(args.output); output.mkdir(parents=True, exist_ok=True)
    labels = read_target_csv(root / "train.csv"); features = pd.read_csv(root / "train_features.csv", dtype={"item_id": str})
    if args.extra_features:
        extra = pd.read_csv(root / f"train_{args.extra_features}.csv", dtype={"item_id": str})
        extra = extra.drop(columns=[c for c in extra if c.endswith("_error")], errors="ignore")
        if set(features.item_id) != set(extra.item_id):
            raise ValueError("Extra feature IDs do not cover the training set")
        features = features.merge(extra, on="item_id", validate="one_to_one")
    frame = labels.merge(features.drop(columns=["feature_error"], errors="ignore"), on="item_id", validate="one_to_one")
    feature_names = [c for c in features.columns if c not in ("item_id", "feature_error")]
    x = frame[feature_names].replace([np.inf, -np.inf], 0).fillna(0); y = frame[TARGET_COLUMNS].to_numpy(np.int8)
    splitter = MultilabelStratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    splits = list(splitter.split(x, y)); oof = np.zeros_like(y, dtype=np.float32)
    assignments = np.full(len(frame), -1)
    for fold, (_, indices) in enumerate(splits): assignments[indices] = fold
    pd.DataFrame({"item_id": frame.item_id, "fold": assignments}).to_csv(output / "folds.csv", index=False)
    (output / "catboost_training_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    for fold, (train_idx, val_idx) in enumerate(splits):
        fold_dir = output / "catboost" / f"fold_{fold}"; fold_dir.mkdir(parents=True, exist_ok=True)
        for j, label in enumerate(TARGET_COLUMNS):
            model = CatBoostClassifier(iterations=args.iterations, depth=7, learning_rate=.045, loss_function="Logloss",
                eval_metric=args.eval_metric, auto_class_weights="SqrtBalanced", random_seed=args.seed + fold,
                l2_leaf_reg=5, random_strength=.5, bootstrap_type="Bernoulli", subsample=.85,
                task_type=args.task_type, thread_count=args.threads, verbose=False, allow_writing_files=False)
            model.fit(x.iloc[train_idx], y[train_idx, j], eval_set=(x.iloc[val_idx], y[val_idx, j]), early_stopping_rounds=120, verbose=200)
            oof[val_idx, j] = model.predict_proba(x.iloc[val_idx])[:, 1]
            model.save_model(fold_dir / f"{label.removeprefix('OUTPUT:')}.cbm")
    oof_frame = pd.DataFrame(oof, columns=[f"p_{c}" for c in TARGET_COLUMNS]); oof_frame.insert(0, "item_id", frame.item_id)
    oof_frame.to_csv(output / "oof_geometry.csv", index=False)
    alpha, rule, thresholds, metrics = optimize_quality_blend(y, oof)
    metadata = {"feature_names": feature_names, "extra_features": args.extra_features, "quality_alpha": alpha, "quality_rule": rule,
                "thresholds": dict(zip(TARGET_COLUMNS, thresholds.tolist())), "oof_metrics": metrics}
    (output / "catboost.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Geometry OOF", metadata)


if __name__ == "__main__": main()
