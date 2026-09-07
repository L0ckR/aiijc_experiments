"""Combine saved test probabilities using the persisted four-source OOF recipe."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import SUBMISSION_COLUMNS, TARGET_COLUMNS
from src.metrics import enforce_quality_consistency
from scripts.experiment_paths import model_default, model_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="submission_runB_blend_platform.csv")
    parser.add_argument("--config", default=model_default("models/ensemble_runB_blend.json"))
    args = parser.parse_args()
    config_path = model_path(args.config)
    config = json.loads(config_path.read_text())
    paths = [model_path(p) for p in config.get("test_sources", [
             "models/test_image_probabilities.csv", "models_runA/test_image_probabilities.csv",
             "models/test_geometry_probabilities.csv", "models_runB/test_image_probabilities.csv"])]
    if len(paths) != 4:
        raise ValueError("Expected four probability sources in ensemble order")
    calibrated_run_b = not paths[-1].exists()
    if calibrated_run_b:
        paths[-1] = model_path("models_runB/test_probabilities.csv")
    arrays, ids = [], None
    for index, path in enumerate(paths):
        frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
        if not frame.index.is_unique or frame.index.hasnans:
            raise ValueError(f"Invalid IDs: {path}")
        if ids is None:
            ids = frame.index.sort_values()
        if set(frame.index) != set(ids):
            raise ValueError(f"Test ID mismatch: {path}")
        values = frame.loc[ids, [f"p_{c}" for c in TARGET_COLUMNS]].to_numpy()
        if calibrated_run_b and index == 3:
            # Compatibility with runB inference completed before raw export was added.
            calibration_path = model_path("models_runB/calibration.json")
            calibration = json.loads(calibration_path.read_text())
            alpha = calibration["quality_alpha"]
            if alpha <= 0:
                raise ValueError("Cannot invert quality calibration with alpha=0")
            implied = enforce_quality_consistency(values, 0, calibration["quality_rule"])[:, -1]
            values[:, -1] = (values[:, -1] - (1 - alpha) * implied) / alpha
        if not np.isfinite(values).all() or values.min() < -1e-6 or values.max() > 1 + 1e-6:
            raise ValueError(f"Invalid probabilities: {path}")
        arrays.append(values.clip(0, 1))
    weights = np.asarray(config["weights"])
    probability = sum(array * weights[:, i] for i, array in enumerate(arrays))
    probability = enforce_quality_consistency(probability, config["quality_alpha"], config["quality_rule"])
    threshold = np.asarray([config["thresholds"][c] for c in TARGET_COLUMNS])
    frame = pd.DataFrame((probability >= threshold).astype(np.int8), columns=SUBMISSION_COLUMNS)
    frame.insert(0, "item_id", ids)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    probability_path = output.with_suffix(".probabilities.csv")
    probability_frame = pd.DataFrame(probability, columns=[f"p_{c}" for c in TARGET_COLUMNS])
    probability_frame.insert(0, "item_id", ids)
    probability_frame.to_csv(probability_path, index=False)
    files = [*paths, config_path, output, probability_path]
    if calibrated_run_b:
        files.append(calibration_path)
    manifest = {"sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                "rows": len(frame), "runB_quality_inverted": calibrated_run_b,
                "oof_metrics": config["oof_metrics"], "leaderboard_score": None}
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {output}: {len(frame)} rows")


if __name__ == "__main__":
    main()
