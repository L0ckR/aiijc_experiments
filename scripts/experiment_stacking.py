"""OOF logistic stacking diagnostic; base learners are not nested-refitted."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def main():
    labels = pd.read_csv("data/AIC_data/train.csv", dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv("models/folds.csv", dtype={"item_id": str}).set_index("item_id").loc[labels.index, "fold"].to_numpy()
    paths = ["models/oof_image.csv", "models_runA/oof_image.csv", "models/oof_geometry.csv", "models_runB/oof_image.csv"]
    arrays = []
    for path in paths:
        frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
        assert frame.index.is_unique and set(frame.index) == set(labels.index)
        arrays.append(frame.loc[labels.index, [f"p_{c}" for c in TARGET_COLUMNS]].to_numpy())
    p = np.stack(arrays, axis=2).clip(1e-5, 1 - 1e-5)
    logits = np.log(p / (1 - p))
    y = labels[TARGET_COLUMNS].to_numpy()
    output = Path("models_stacking")
    output.mkdir(exist_ok=True)
    results = {}
    for mode in ["same_label", "cross_label"]:
        oof = np.zeros_like(y, dtype=float)
        for fold in sorted(set(folds)):
            train, valid = folds != fold, folds == fold
            for j in range(11):
                x = logits[:, j, :] if mode == "same_label" else logits.reshape(len(y), -1)
                model = LogisticRegression(C=.1, max_iter=1000, random_state=42)
                model.fit(x[train], y[train, j])
                oof[valid, j] = model.predict_proba(x[valid])[:, 1]
            print(f"{mode}: fold {fold} complete", flush=True)
        alpha, rule, threshold, metrics = optimize_quality_blend(y, oof)
        heldout = np.zeros_like(y)
        for fold in sorted(set(folds)):
            train, valid = folds != fold, folds == fold
            a, r, t, _ = optimize_quality_blend(y[train], oof[train])
            heldout[valid] = enforce_quality_consistency(oof[valid], a, r) >= t
        config = {"sources": paths, "mode": mode, "C": .1, "seed": 42,
                  "quality_alpha": alpha, "quality_rule": rule,
                  "thresholds": dict(zip(TARGET_COLUMNS, threshold.tolist())),
                  "oof_metrics": metrics, "heldout_calibration_metrics": competition_score(y, heldout),
                  "caveat": "Base learners not refitted in outer splits; this is not fully nested validation."}
        frame = pd.DataFrame(oof, columns=[f"p_{c}" for c in TARGET_COLUMNS])
        frame.insert(0, "item_id", labels.index)
        frame.to_csv(output / f"oof_{mode}.csv", index=False)
        (output / f"{mode}.json").write_text(json.dumps(config, indent=2) + "\n")
        results[mode] = {k: config[k] for k in ["oof_metrics", "heldout_calibration_metrics"]}
    Path("reports/stacking_experiment.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
