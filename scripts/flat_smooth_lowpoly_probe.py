"""Small fixed diagnostic of flat-versus-smooth normal-map differences."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.flat_smooth_raster import canonical_bases, difference_features, render_normal_pair
from src.paths import build_file_index, resolve_split_dir


def stable_take(ids: list[str], count: int, salt: str) -> list[str]:
    return sorted(ids, key=lambda item: hashlib.sha256(f"{salt}:{item}".encode()).hexdigest())[:count]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = Path(config["output"])
    if (output / "results.json").exists():
        raise FileExistsError("Fresh result path required")

    labels = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv(config["folds"], dtype={"item_id": str}).set_index("item_id")
    geometry = pd.read_csv(config["geometry"], dtype={"item_id": str}).set_index("item_id")
    frame = labels.join(folds).join(geometry[["log_faces"]])
    allowed = (frame["fold"] != 0) & (np.expm1(frame["log_faces"]) <= config["max_faces"])
    positives = frame.index[allowed & (frame["OUTPUT:lowpoly"] == 1)].tolist()
    negatives = frame.index[allowed & (frame["OUTPUT:quality"] == 1)].tolist()
    count = int(config["rows_per_class"])
    positive_selection = stable_take(positives, count, "lowpoly")
    negative_mode = config.get("negative_mode", "quality")
    if negative_mode == "quality":
        negative_selection = stable_take(negatives, count, "good")
    elif negative_mode == "face_matched_non_lowpoly":
        available = set(frame.index[allowed & (frame["OUTPUT:lowpoly"] == 0)].tolist())
        negative_selection = []
        for positive in positive_selection:
            target = float(frame.loc[positive, "log_faces"])
            choice = min(
                available,
                key=lambda item: (
                    abs(float(frame.loc[item, "log_faces"]) - target),
                    hashlib.sha256(f"match:{positive}:{item}".encode()).hexdigest(),
                ),
            )
            negative_selection.append(choice)
            available.remove(choice)
    else:
        raise ValueError(f"Unknown negative mode: {negative_mode}")
    selected = positive_selection + negative_selection
    targets = np.r_[np.ones(count, dtype=np.int8), np.zeros(count, dtype=np.int8)]
    index = build_file_index(resolve_split_dir(Path(config["data"]), "train"), ".npz")

    started = time.monotonic()
    rows = []
    for position, item_id in enumerate(selected):
        with np.load(index[item_id], allow_pickle=False) as mesh:
            vertices, faces = mesh["vertices"], mesh["faces"]
        view_features = []
        for basis in canonical_bases():
            flat, smooth, mask = render_normal_pair(
                vertices,
                faces,
                basis,
                size=int(config["image_size"]),
                weld_tolerance=config.get("weld_tolerance"),
            )
            view_features.append(difference_features(flat, smooth, mask))
        values = np.stack(view_features)
        rows.append(np.r_[values.mean(axis=0), values.max(axis=0), values.std(axis=0)])
        print(f"PROGRESS {position + 1}/{len(selected)}", flush=True)
    features = np.stack(rows)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite flat/smooth features")

    diagnostics = []
    for column in range(features.shape[1]):
        auc = roc_auc_score(targets, features[:, column])
        direction = 1 if auc >= 0.5 else -1
        diagnostics.append(
            {
                "column": column,
                "roc_auc": float(max(auc, 1 - auc)),
                "direction": direction,
                "average_precision_oriented": float(
                    average_precision_score(targets, direction * features[:, column])
                ),
            }
        )
    best = max(diagnostics, key=lambda row: row["roc_auc"])
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(features).assign(item_id=selected, lowpoly=targets).to_csv(
        output / "features.csv", index=False
    )
    negative_label = "good" if negative_mode == "quality" else "non_lowpoly"
    result = {
        "status": "completed_descriptive_probe",
        "rows": len(selected),
        "class_counts": {"lowpoly": count, negative_label: count},
        "selection": f"non-fold0, <= {config['max_faces']} faces, negative_mode={negative_mode}",
        "image_size": int(config["image_size"]),
        "views": 6,
        "weld_tolerance": config.get("weld_tolerance"),
        "feature_dimensions": int(features.shape[1]),
        "best_univariate": best,
        "all_univariate": diagnostics,
        "seconds": time.monotonic() - started,
        "limitations": "Label-stratified small descriptive probe; no classifier F1, independent validation, semantic matching or LB claim.",
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
