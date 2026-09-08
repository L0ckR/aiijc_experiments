from __future__ import annotations

import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from torch.utils.data import DataLoader

from src.config import TARGET_COLUMNS, SUBMISSION_COLUMNS
from src.data import flip_normalized_normal_maps
from src.data_v2 import MultiViewDatasetStrict as MultiViewDataset
from src.metrics import enforce_quality_consistency
from src.inference_preflight import preflight_components
from src.inference_contract import validate_legacy_inference_contract
from src.precision_contract import apply_precision_contract, resolve_precision_contract
from src.model import MultiViewNet
from src.paths import resolve_data_root
from src.prediction_inputs import read_prediction_inputs
from scripts.experiment_paths import model_default, model_path


def raw_output_directory(models, override=None):
    destination = Path(override) if override else Path(models)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


@torch.inference_mode()
def infer(model, loader, device, tta=True, tta_mode='legacy'):
    output = []
    for batch in loader:
        images, geometry = batch["images"].to(device), batch["geometry"].to(device)
        logits = model(images, geometry)
        if tta and tta_mode != 'none':
            logits = (logits + model(flip_normalized_normal_maps(images, tta_mode), geometry)) / 2
        output.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(output)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--models", default=model_default("models"))
    ap.add_argument("--out", default="submission.csv"); ap.add_argument("--probabilities-out", default=model_default("models/test_probabilities.csv"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--test-ids", help="Authoritative test.csv; defaults to data/test.csv")
    ap.add_argument("--image-only", action="store_true", help="Skip CatBoost blending and use image calibration")
    ap.add_argument("--disable-tf32", action="store_true", help="Disable TF32 for an unversioned historical replay; must agree with any saved precision contract")
    ap.add_argument("--raw-probabilities-dir", help="Separate raw-probability cache directory; default is the model directory")
    ap.add_argument('--tta-mode', choices=('foreground', 'none', 'legacy'),
                    help='Must agree with the saved OOF calibration')
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-tta", action="store_true", help='Requires calibration fitted without TTA')
    args = ap.parse_args()
    if args.no_tta and args.tta_mode not in (None, 'none'):
        raise ValueError('--no-tta conflicts with --tta-mode')
    root, models = resolve_data_root(args.data), model_path(args.models)
    checkpoints, cat_folds, calibration_path, checkpoint_metadata = preflight_components(
        models, image_only=args.image_only, include_checkpoint_metadata=True)
    config = json.loads(calibration_path.read_text(encoding='utf-8'))
    requested_tta = 'none' if args.no_tta else args.tta_mode
    tta_mode = validate_legacy_inference_contract(
        config, checkpoint_metadata, ensemble=bool(cat_folds), requested_tta=requested_tta)
    precision, precision_source = resolve_precision_contract(
        config, checkpoint_metadata, disable_tf32=args.disable_tf32)
    apply_precision_contract(precision)
    frame, image_index, geometry = read_prediction_inputs(args.data, root, args.test_ids)
    raw_output = raw_output_directory(models, args.raw_probabilities_dir)
    (raw_output / 'inference_runtime.json').write_text(json.dumps({
        'precision_contract': precision, 'precision_source': precision_source,
        'torch_version': torch.__version__, 'image_tta_mode': tta_mode,
        'calibration_path': str(calibration_path), 'checkpoints': [str(p) for p in checkpoints],
        'note': 'Backend flags only; model-internal autocast is a separate setting.',
    }, indent=2) + '\n', encoding='utf-8')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); image_probabilities = []
    for path in checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        fold_geometry = geometry[["item_id", *saved["feature_names"]]]
        dataset = MultiViewDataset(frame, image_index, fold_geometry, saved["image_size"], train=False)
        dataset.geometry = (dataset.geometry - saved["geometry_mean"]) / saved["geometry_std"]
        loader = DataLoader(dataset, args.batch_size, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
        model = MultiViewNet(len(saved["feature_names"]), len(TARGET_COLUMNS), saved["backbone"], pretrained=False).to(device, memory_format=torch.channels_last)
        model.load_state_dict(saved["model"]); model.eval()
        image_probabilities.append(infer(model, loader, device, tta_mode != 'none', tta_mode))
    pi = np.mean(image_probabilities, axis=0)
    pd.concat((frame, pd.DataFrame(pi, columns=[f"p_{c}" for c in TARGET_COLUMNS])), axis=1).to_csv(
        raw_output / "test_image_probabilities.csv", index=False)

    ensemble_path = models / "ensemble.json"
    if ensemble_path.exists() and not args.image_only:
        cat_meta = json.loads((models / "catboost.json").read_text(encoding="utf-8"))
        x = frame.merge(geometry, on="item_id", validate="one_to_one")[cat_meta["feature_names"]].replace([np.inf, -np.inf], 0).fillna(0)
        fold_predictions = []
        for fold_dir in cat_folds:
            prediction = np.zeros((len(frame), len(TARGET_COLUMNS)), np.float32)
            for j, label in enumerate(TARGET_COLUMNS):
                model = CatBoostClassifier(); model.load_model(fold_dir / f"{label.removeprefix('OUTPUT:')}.cbm")
                prediction[:, j] = model.predict_proba(x)[:, 1]
            fold_predictions.append(prediction)
        if fold_predictions:
            pg = np.mean(fold_predictions, axis=0)
            pd.concat((frame, pd.DataFrame(pg, columns=[f"p_{c}" for c in TARGET_COLUMNS])), axis=1).to_csv(
                raw_output / "test_geometry_probabilities.csv", index=False)
            weights = np.asarray([config["image_weights"][c] for c in TARGET_COLUMNS])
            probabilities = pi * weights + pg * (1 - weights)
        else:
            raise RuntimeError("Preflight passed but no CatBoost predictions were produced")
    else:
        probabilities = pi
    if config.get("threshold_optimizer") == "float64_v2":
        probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = enforce_quality_consistency(probabilities, config["quality_alpha"], config.get("quality_rule", "product"))
    thresholds = np.asarray([config["thresholds"][c] for c in TARGET_COLUMNS])
    binary = (probabilities >= thresholds).astype(np.int8)
    probability_frame = pd.concat((frame, pd.DataFrame(probabilities, columns=[f"p_{c}" for c in TARGET_COLUMNS])), axis=1)
    Path(args.probabilities_out).parent.mkdir(parents=True, exist_ok=True); probability_frame.to_csv(args.probabilities_out, index=False)
    submission = pd.concat((frame, pd.DataFrame(binary, columns=SUBMISSION_COLUMNS)), axis=1)
    submission.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(submission)} rows, positive rates={submission[SUBMISSION_COLUMNS].mean().round(3).to_dict()}")


if __name__ == "__main__": main()
