"""Independently replay every final answer from saved linear-model coefficients."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from src.block_calibration_v2 import validate_recipe
from src.config import SUBMISSION_COLUMNS
from src.input_contracts import read_item_ids
from src.nested_seven_contract import SOURCES


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manual_meta(models, inputs):
    if len(models) != 11 or inputs.ndim != 3 or inputs.shape[1:] != (11, 7):
        raise ValueError("expected eleven same-label models and seven ordered inputs")
    probability = np.clip(np.asarray(inputs, dtype=np.float64), 1e-5, 1 - 1e-5)
    logits = np.log(probability / (1 - probability))
    raw = np.empty(inputs.shape[:2], dtype=np.float64)
    for j, model in enumerate(models):
        if isinstance(model, float):
            if model not in (0., 1.):
                raise ValueError("invalid constant model")
            raw[:, j] = model
        else:
            if model.coef_.shape != (1, 7) or model.classes_.tolist() != [0, 1]:
                raise ValueError("meta coefficient/class order mismatch")
            raw[:, j] = expit(logits[:, j, :] @ model.coef_[0] + model.intercept_[0])
    return raw


def manual_binary(raw, recipe):
    recipe = validate_recipe(recipe)
    quality = recipe["quality"]
    no_defect = (np.prod(1 - raw[:, :10], axis=1) if quality["rule"] == "product"
                 else 1 - raw[:, :10].max(axis=1))
    good = quality["alpha"] * raw[:, 10] + (1 - quality["alpha"]) * no_defect
    binary = np.column_stack((raw[:, :10] >= np.asarray(recipe["defects"]["thresholds"], dtype=np.float64),
                              good >= quality["threshold"])).astype(np.int8)
    return binary


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "meta", "predictions", "submission", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = json.loads(args.config.read_text())
    root = Path(config["report"])
    manifest = json.loads((root / "test_source_manifest.json").read_text())
    package_path = Path(manifest["package"])
    if manifest["status"] != "PASS" or manifest["package_sha256"] != sha(package_path):
        raise ValueError("source package manifest mismatch")
    if manifest["sources"] != list(SOURCES) or manifest["config_sha256"] != sha(args.config):
        raise ValueError("source order/config mismatch")
    train_ids, test_ids = read_item_ids(config["labels"]), read_item_ids(config["test_ids"])
    state = joblib.load(args.meta)
    if state["sources"] != list(SOURCES) or state["training_ids"] != train_ids:
        raise ValueError("final meta full-OOF training lineage mismatch")
    with np.load(package_path, allow_pickle=False) as package:
        if package["item_id"].astype(str).tolist() != test_ids:
            raise ValueError("source IDs differ from authoritative test")
        inputs = np.stack([package[source] for source in SOURCES], axis=2)
    raw = manual_meta(state["models"], inputs)
    binary = manual_binary(raw, state["calibration"])
    with np.load(args.predictions, allow_pickle=False) as prediction:
        if prediction["test_item_id"].astype(str).tolist() != test_ids:
            raise ValueError("final prediction IDs differ")
        delta = float(np.abs(raw - prediction["test_raw"]).max())
        if delta > 1e-12 or not np.array_equal(binary, prediction["test_binary"]):
            raise ValueError("independent meta/calibration replay differs")
    frame = pd.read_csv(args.submission, dtype={"item_id": str})
    if frame.columns.tolist() != ["item_id", *SUBMISSION_COLUMNS] or frame.item_id.tolist() != test_ids:
        raise ValueError("submission schema/order mismatch")
    if not np.array_equal(frame[SUBMISSION_COLUMNS].to_numpy(), binary):
        raise ValueError("submission differs from independent binary replay")
    audit = {"status": "PASS", "rows": len(test_ids), "sources": list(SOURCES),
             "training_rows_per_base_and_meta": len(train_ids), "changed_binary_cells": 0,
             "manual_meta_max_abs_delta": delta, "submission_sha256": sha(args.submission),
             "meta_sha256": sha(args.meta), "predictions_sha256": sha(args.predictions),
             "package_sha256": sha(package_path), "runner_sha256": sha(__file__),
             "positive_counts": dict(zip(SUBMISSION_COLUMNS, binary.sum(axis=0).tolist())),
             "local_score": None, "score_note": "Full refit/export supplies no new independent score."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
