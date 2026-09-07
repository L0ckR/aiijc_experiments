"""Rebuild the selected stat10 control and replace only its DINO probabilities."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import SUBMISSION_COLUMNS, TARGET_COLUMNS
from src.metrics import enforce_quality_consistency


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_probabilities(path: str, ids: pd.Index) -> np.ndarray:
    frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
    columns = ["p_" + name for name in TARGET_COLUMNS]
    if not frame.index.is_unique or set(frame.index) != set(ids):
        raise ValueError(f"ID contract failed: {path}")
    values = frame.loc[ids, columns].to_numpy(np.float64)
    if values.shape != (len(ids), 11) or not np.isfinite(values).all():
        raise ValueError(f"value contract failed: {path}")
    if np.any((values < 0) | (values > 1)):
        raise ValueError(f"probability range failed: {path}")
    return values


def pin(path: str, expected: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}: {actual} != {expected}")
    return actual


def recipe_from_sources(config: dict) -> tuple[dict, dict]:
    calibration = json.loads(Path(config["recipes"]["old_blend_calibration"]).read_text())
    old = calibration["recipes"]["blend"]
    stat_results = json.loads(Path(config["recipes"]["stat_pair_results"]).read_text())
    stat = next(x["recipe"] for x in stat_results["outcomes"] if x["name"] == "stat10")
    if old["siglip_weight"] != 0.5 or old["rule"] != "product":
        raise ValueError("unexpected old blend recipe")
    if stat["weights"] != [0.45, 0.45, 0.1] or stat["rule"] != "product":
        raise ValueError("unexpected stat10 recipe")
    return old, stat


def compose(siglip: np.ndarray, dino: np.ndarray, stat: np.ndarray,
            old: dict, stat_recipe: dict) -> np.ndarray:
    defect_raw = 0.45 * siglip + 0.45 * dino + 0.10 * stat
    defect_prob = enforce_quality_consistency(
        defect_raw, float(stat_recipe["alpha"]), stat_recipe["rule"]
    )
    quality_raw = 0.5 * siglip + 0.5 * dino
    quality_prob = enforce_quality_consistency(
        quality_raw, float(old["alpha"]), old["rule"]
    )
    result = (defect_prob >= np.asarray(stat_recipe["thresholds"])).astype(np.int8)
    result[:, -1] = (
        quality_prob[:, -1] >= float(old["thresholds"][-1])
    ).astype(np.int8)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--verify-control-only", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text())
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)

    pinned = {path: pin(path, digest) for path, digest in config["sha256"].items()}
    best = pd.read_csv(config["selected_submission"], dtype={"item_id": str})
    if best.columns.tolist() != ["item_id", *SUBMISSION_COLUMNS] or not best.item_id.is_unique:
        raise ValueError("selected submission schema/ID contract failed")
    ids = pd.Index(best.item_id)
    test_ids = pd.Index(pd.read_csv(config["test_ids"], dtype={"item_id": str}).item_id)
    if set(ids) != set(test_ids) or len(ids) != 669:
        raise ValueError("test ID contract failed")

    siglip = load_probabilities(config["sources"]["old_siglip"], ids)
    old_dino = load_probabilities(config["sources"]["old_dino"], ids)
    stat = load_probabilities(config["sources"]["stat"], ids)
    old_recipe, stat_recipe = recipe_from_sources(config)
    control = compose(siglip, old_dino, stat, old_recipe, stat_recipe)
    expected = best[SUBMISSION_COLUMNS].to_numpy(np.int8)
    if not np.array_equal(control, expected):
        raise ValueError(f"control replay differs in {np.count_nonzero(control != expected)} cells")

    lineage = {
        "status": "pass",
        "selected_submission": config["selected_submission"],
        "selected_submission_sha256": sha256(config["selected_submission"]),
        "control_binary_exact": True,
        "control_differing_cells": 0,
        "rows": len(ids),
        "old_quality_recipe": old_recipe,
        "stat10_recipe": stat_recipe,
        "source_sha256": pinned,
        "script_sha256": sha256(__file__),
        "config_sha256": sha256(config_path),
        "interpretation": "The selected LB artifact is reproduced exactly before changing DINO.",
    }
    (output / "source_lineage.json").write_text(json.dumps(lineage, indent=2) + "\n")
    if args.verify_control_only:
        return

    if (output / "results.json").exists() or (output / "candidate_old_siglip_new_dino.csv").exists():
        raise FileExistsError("immutable result artifact already exists")
    fold1 = load_probabilities(config["sources"]["new_dino_fold1"], ids)
    fold2 = load_probabilities(config["sources"]["new_dino_fold2"], ids)
    new_dino = load_probabilities(config["sources"]["new_dino_mean"], ids)
    mean_error = float(np.max(np.abs(new_dino - (fold1 + fold2) / 2)))
    if mean_error > 5e-8:
        raise ValueError(f"new DINO mean contract failed: {mean_error}")
    candidate = compose(siglip, new_dino, stat, old_recipe, stat_recipe)

    control_frame = best.copy()
    candidate_frame = pd.DataFrame(candidate, columns=SUBMISSION_COLUMNS)
    candidate_frame.insert(0, "item_id", ids)
    control_path = output / "control_rebuilt.csv"
    candidate_path = output / "candidate_old_siglip_new_dino.csv"
    control_frame.to_csv(control_path, index=False)
    candidate_frame.to_csv(candidate_path, index=False)
    if sha256(control_path) != sha256(config["selected_submission"]):
        raise ValueError("byte-exact control CSV replay failed")

    changed = candidate != control
    results = {
        "status": "completed_test_only_counterfactual",
        "rows": len(ids),
        "control_binary_exact": True,
        "control_csv_byte_exact": True,
        "new_dino_mean_max_abs_error": mean_error,
        "changed_cells": int(changed.sum()),
        "changed_objects": int(changed.any(axis=1).sum()),
        "changed_cells_by_target": {
            name: int(changed[:, j].sum()) for j, name in enumerate(TARGET_COLUMNS)
        },
        "positive_counts_control": {
            name: int(control[:, j].sum()) for j, name in enumerate(TARGET_COLUMNS)
        },
        "positive_counts_candidate": {
            name: int(candidate[:, j].sum()) for j, name in enumerate(TARGET_COLUMNS)
        },
        "recipes": {"old_quality": old_recipe, "stat10_defects": stat_recipe},
        "source_sha256": {path: sha256(path) for path in config["sha256"]},
        "artifact_sha256": {
            "control_rebuilt.csv": sha256(control_path),
            "candidate_old_siglip_new_dino.csv": sha256(candidate_path),
        },
        "score": None,
        "leaderboard_score": None,
        "decision": "No local gain claim: this is a fixed test-only model-replacement counterfactual.",
        "limitations": [
            "Fold1 and fold2 DINO checkpoints both trained with original fold0 rows, so fold0 evaluation would be invalid.",
            "New DINO checkpoints train on 5999 and 5968 rows respectively; old SigLIP and old DINO full-refit sources train on 8964 rows.",
            "The candidate must be interpreted separately from the fixed-model stacking replay.",
        ],
        "script_sha256": sha256(__file__),
        "config_sha256": sha256(config_path),
    }
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
