"""Compare fixed and per-class runB weights with held-out calibration folds.

This is a calibration diagnostic on existing OOF predictions, not fully
nested model CV: base model training splits and the older weights are fixed.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend, optimize_thresholds


def main():
    labels = pd.read_csv("data/AIC_data/train.csv", dtype={"item_id": str}).set_index("item_id")
    fold = pd.read_csv("models/folds.csv", dtype={"item_id": str}).set_index("item_id").loc[labels.index, "fold"].to_numpy()
    sources = ["models/oof_image.csv", "models_runA/oof_image.csv", "models/oof_geometry.csv", "models_runB/oof_image.csv"]
    arrays = []
    for path in sources:
        frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
        assert frame.index.is_unique and set(frame.index) == set(labels.index)
        arrays.append(frame.loc[labels.index, [f"p_{c}" for c in TARGET_COLUMNS]].to_numpy())
    old = json.loads(Path("models/ensemble_image_geometry_search.json").read_text())
    weights = np.asarray(old["weights"])
    base = sum(arrays[i] * weights[:, i] for i in range(3))
    y = labels[TARGET_COLUMNS].to_numpy()
    predictions = {name: np.zeros_like(y) for name in ["previous", "fixed_half", "per_class"]}
    records = []
    for held in sorted(set(fold)):
        train, valid = fold != held, fold == held
        selected = np.full(11, .5)
        for j in range(10):
            best = -1
            for weight in [0, .25, .5, .75, 1]:
                p = base[train, j:j+1] * (1 - weight) + arrays[3][train, j:j+1] * weight
                threshold = optimize_thresholds(y[train, j:j+1], p)
                score = f1_score(y[train, j], (p >= threshold)[:, 0], zero_division=0)
                if score > best:
                    best, selected[j] = score, weight
        for name, mix in [("previous", np.zeros(11)), ("fixed_half", np.full(11, .5)), ("per_class", selected)]:
            p = base * (1 - mix) + arrays[3] * mix
            alpha, rule, threshold, _ = optimize_quality_blend(y[train], p[train])
            pred = enforce_quality_consistency(p[valid], alpha, rule) >= threshold
            predictions[name][valid] = pred
            records.append({"fold": int(held), "method": name, "runB_weights": mix.tolist(),
                            **competition_score(y[valid], pred)})
    result = {"caveat": "Held-out calibration only; not fully nested model CV. Older ensemble weights used all OOF labels.",
              "folds": records, "pooled": {name: competition_score(y, p) for name, p in predictions.items()}}
    Path("reports/runB_calibration_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    rows = []
    for j, label in enumerate(TARGET_COLUMNS):
        row = {"label": label.removeprefix("OUTPUT:"), "positives": int(y[:, j].sum())}
        for name, p in predictions.items():
            row[name + "_f1"] = f1_score(y[:, j], p[:, j], zero_division=0)
        rows.append(row)
    pd.DataFrame(rows).to_csv("reports/runB_per_class_audit.csv", index=False)
    print(json.dumps(result["pooled"], indent=2))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
