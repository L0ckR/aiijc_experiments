from __future__ import annotations

import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.label_schema import read_target_csv
from src.reflection_protocol import validate_mode
from src.precision_contract import validate_precision_contract
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency
from src.calibration_thresholds import optimize_f1_thresholds as optimize_thresholds
from src.paths import resolve_data_root
from scripts.experiment_paths import model_default, model_path


def copy_image_inference_contract(image_calibration, ensemble_config):
    ensemble_config['image_tta_mode'] = validate_mode(image_calibration.get('image_tta_mode', 'legacy'))
    if 'precision_contract' in image_calibration:
        ensemble_config['precision_contract'] = validate_precision_contract(image_calibration['precision_contract'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--models", default=model_default("models")); args = ap.parse_args()
    root, models = resolve_data_root(args.data), model_path(args.models)
    labels = read_target_csv(root / "train.csv")
    image_raw = read_target_csv(models / "oof_image.csv", probabilities=True)
    geometry_raw = read_target_csv(models / "oof_geometry.csv", probabilities=True)
    if set(image_raw.item_id) != set(labels.item_id) or set(geometry_raw.item_id) != set(labels.item_id):
        raise ValueError("OOF IDs must exactly match labels")
    image = labels[["item_id"]].merge(image_raw, on="item_id", validate="one_to_one", sort=False)
    geometry = labels[["item_id"]].merge(geometry_raw, on="item_id", validate="one_to_one", sort=False)
    if len(image) != len(labels) or len(geometry) != len(labels): raise ValueError("OOF coverage differs from labels")
    columns = ["p_" + c for c in TARGET_COLUMNS]
    y = labels[TARGET_COLUMNS].to_numpy(np.int8); pi = image[columns].to_numpy(); pg = geometry[columns].to_numpy()
    weights = np.ones(len(TARGET_COLUMNS), np.float32); blended = np.empty_like(pi)
    for j, label in enumerate(TARGET_COLUMNS):
        best = (-1, None, None)
        for w in np.linspace(0, 1, 9):
            probability = w * pi[:, j] + (1 - w) * pg[:, j]
            threshold = optimize_thresholds(y[:, [j]], probability[:, None])[0]
            value = f1_score(y[:, j], probability >= threshold, zero_division=0)
            if value > best[0]: best = (value, float(w), probability)
        weights[j], blended[:, j] = best[1], best[2]
        print(label, "image_weight=", best[1], "f1=", best[0])
    best = (-1, None, None, None, None)
    for rule in ("product", "max"):
        for alpha in np.linspace(0, 1, 21):
            candidate = enforce_quality_consistency(blended, float(alpha), rule); thresholds = optimize_thresholds(y, candidate)
            metrics = competition_score(y, candidate >= thresholds)
            if metrics["score"] > best[0]: best = (metrics["score"], float(alpha), rule, thresholds, metrics)
    config = {"threshold_optimizer": "float64_v2", "image_weights": dict(zip(TARGET_COLUMNS, weights.tolist())), "quality_alpha": best[1], "quality_rule": best[2],
              "thresholds": dict(zip(TARGET_COLUMNS, best[3].tolist())), "oof_metrics": best[4]}
    image_calibration = json.loads((models / 'calibration.json').read_text(encoding='utf-8'))
    copy_image_inference_contract(image_calibration, config)
    (models / "ensemble.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Ensemble OOF", config)


if __name__ == "__main__": main()
