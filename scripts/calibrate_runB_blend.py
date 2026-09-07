"""Reproduce the fixed 50% runB blend experiment on aligned OOF predictions."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS
from src.metrics import optimize_quality_blend
from src.metrics import optimize_thresholds
from sklearn.metrics import f1_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", action="store_true")
    args = parser.parse_args()
    labels = pd.read_csv("data/AIC_data/train.csv", dtype={"item_id": str}).set_index("item_id")
    sources = ["models/oof_image.csv", "models_runA/oof_image.csv",
               "models/oof_geometry.csv", "models_runB/oof_image.csv"]
    arrays = []
    for path in sources:
        frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
        if not frame.index.is_unique or set(frame.index) != set(labels.index):
            raise ValueError(f"OOF coverage mismatch: {path}")
        arrays.append(frame.loc[labels.index, [f"p_{c}" for c in TARGET_COLUMNS]].to_numpy())
    previous = json.loads(Path("models/ensemble_image_geometry_search.json").read_text())
    old_weights = np.asarray(previous["weights"])
    shares = np.full(11, .5)
    if args.per_class:
        base = sum(arrays[i] * old_weights[:, i] for i in range(3))
        y = labels[TARGET_COLUMNS].to_numpy()
        for j in range(10):
            best = -1
            for share in [0, .25, .5, .75, 1]:
                candidate = base[:, j:j+1] * (1 - share) + arrays[3][:, j:j+1] * share
                threshold = optimize_thresholds(y[:, j:j+1], candidate)
                score = f1_score(y[:, j], (candidate >= threshold)[:, 0], zero_division=0)
                if score > best:
                    best, shares[j] = score, share
    weights = np.column_stack((old_weights * (1 - shares[:, None]), shares))
    probability = sum(array * weights[:, i] for i, array in enumerate(arrays))
    alpha, rule, thresholds, metrics = optimize_quality_blend(labels[TARGET_COLUMNS].to_numpy(), probability)
    config = {"sources": sources, "weights": weights.tolist(), "quality_alpha": alpha,
              "quality_rule": rule, "thresholds": dict(zip(TARGET_COLUMNS, thresholds.tolist())),
              "oof_metrics": metrics,
              "evaluation_note": "Weights and thresholds selected on OOF; not an independent leaderboard estimate."}
    output = Path("models/ensemble_runB_per_class.json" if args.per_class else "models/ensemble_runB_blend.json")
    output.write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
