"""Describe fixed depth12-vs-depth4 binary transitions; no fitting or calibration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def f1(y: np.ndarray, b: np.ndarray) -> float:
    tp = int(np.sum((y == 1) & (b == 1)))
    fp = int(np.sum((y == 0) & (b == 1)))
    fn = int(np.sum((y == 1) & (b == 0)))
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def score_parts(y: np.ndarray, b: np.ndarray) -> dict:
    support = y[:, :10].sum(0).astype(np.float64)
    label_f1 = np.asarray([f1(y[:, j], b[:, j]) for j in range(11)])
    defect = float(np.dot(label_f1[:10], support) / support.sum())
    return {"label_f1": label_f1.tolist(), "quality_points": 10 * float(label_f1[10]),
            "defect_points": 10 * defect, "score": 10 * (float(label_f1[10]) + defect)}


def load_predictions(path: str | Path, expected_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as value:
        if set(value.files) != {"item_id", "probability", "prediction", "replay_probability"}:
            raise ValueError(f"Unexpected prediction schema: {path}")
        ids = value["item_id"].astype(str)
        p = value["probability"].astype(np.float64)
        b = value["prediction"]
    if not np.array_equal(ids, expected_ids) or p.shape != (len(ids), 11) or b.shape != p.shape:
        raise ValueError(f"Prediction ID/shape mismatch: {path}")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not np.isin(b, [0, 1]).all():
        raise ValueError(f"Invalid prediction values: {path}")
    return p, b.astype(np.uint8)


def transition(y: np.ndarray, old: np.ndarray, new: np.ndarray) -> dict:
    return {
        "old_tp": int(np.sum((y == 1) & (old == 1))), "old_fp": int(np.sum((y == 0) & (old == 1))),
        "old_fn": int(np.sum((y == 1) & (old == 0))), "old_tn": int(np.sum((y == 0) & (old == 0))),
        "fp_to_tn": int(np.sum((y == 0) & (old == 1) & (new == 0))),
        "tn_to_fp": int(np.sum((y == 0) & (old == 0) & (new == 1))),
        "fn_to_tp": int(np.sum((y == 1) & (old == 0) & (new == 1))),
        "tp_to_fn": int(np.sum((y == 1) & (old == 1) & (new == 0))),
        "wrong_to_right": int(np.sum((old != y) & (new == y))),
        "right_to_wrong": int(np.sum((old == y) & (new != y))),
    }


def main(config_path: Path) -> None:
    cfg = json.loads(config_path.read_text())
    for path, expected in cfg["input_sha256"].items():
        if sha256(path) != expected:
            raise ValueError(f"Pinned input changed: {path}")
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    cal_ids = np.asarray(manifest["parts"]["calibration"]["ids"], str)
    screen_ids = np.asarray(manifest["parts"]["screen"]["ids"], str)
    expected_ids = np.concatenate([cal_ids, screen_ids])
    if len(expected_ids) != 1521 or len(set(expected_ids)) != 1521:
        raise ValueError("Expected fixed 500+1021 IDs")

    # Labels are intentionally loaded only after every input hash and prediction contract passes.
    loaded = {}
    for seed in cfg["seeds"]:
        for depth in cfg["depths"]:
            key = f"depth{depth}_seed{seed}"
            loaded[key] = load_predictions(cfg["predictions"][key], expected_ids)
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str})
    manifest_ids = sum((manifest["parts"][p]["ids"] for p in ("train", "calibration", "screen")), [])
    if not labels["item_id"].is_unique or not set(manifest_ids).issubset(set(labels["item_id"])):
        raise ValueError("Canonical label/manifest ID mismatch")
    indexed = labels.set_index("item_id")
    y = indexed.loc[screen_ids, TARGET_COLUMNS].to_numpy()
    if y.shape != (1021, 11) or not np.isin(y, [0, 1]).all():
        raise ValueError("Canonical screen labels invalid")
    y = y.astype(np.uint8)

    result = {"status": "completed", "analysis_kind": "fixed_saved_binary_transition_diagnostic",
              "training": False, "threshold_fitting": False, "screen_reused": True,
              "target_columns": TARGET_COLUMNS, "seeds": {}}
    rows = []
    for seed in cfg["seeds"]:
        old = loaded[f"depth4_seed{seed}"][1][500:]
        new = loaded[f"depth12_seed{seed}"][1][500:]
        before, after = score_parts(y, old), score_parts(y, new)
        per_label = {}
        for j, label in enumerate(TARGET_COLUMNS):
            item = transition(y[:, j], old[:, j], new[:, j])
            item.update({"old_f1": before["label_f1"][j], "new_f1": after["label_f1"][j],
                         "delta_f1": after["label_f1"][j] - before["label_f1"][j]})
            per_label[label] = item
            rows.append({"seed": seed, "label": label, **item})
        new_qfp = (y[:, 10] == 0) & (old[:, 10] == 0) & (new[:, 10] == 1)
        repaired_defect = (y[:, :10] == 1) & (old[:, :10] == 0) & (new[:, :10] == 1)
        qdep = {"new_quality_fp_rows": int(new_qfp.sum()),
                "new_quality_fp_with_any_true_defect": int(np.sum(new_qfp & (y[:, :10].sum(1) > 0))),
                "new_quality_fp_with_any_repaired_true_defect": int(np.sum(new_qfp & repaired_defect.any(1))),
                "repaired_true_defect_cells_on_new_quality_fp_rows": int(repaired_defect[new_qfp].sum()),
                "repaired_true_defect_cells_by_label": {TARGET_COLUMNS[j]: int(repaired_defect[new_qfp, j].sum()) for j in range(10)}}
        result["seeds"][str(seed)] = {"depth4": before, "depth12": after,
            "delta": {"quality_points": after["quality_points"] - before["quality_points"],
                      "defect_points": after["defect_points"] - before["defect_points"],
                      "score": after["score"] - before["score"]},
            "per_label_transitions": per_label, "quality_defect_cooccurrence": qdep}
    output = Path(cfg["output"]); output.mkdir(parents=True, exist_ok=False)
    result["input_sha256"] = cfg["input_sha256"]
    result["source_sha256"] = sha256(__file__)
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "transitions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True, type=Path)
    main(parser.parse_args().config)
