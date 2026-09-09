"""Two fixed CatBoost fits replacing only 127 nonlocal triangle measurements.

The four historic controls are never refit here.  They are replayed from their
saved models and preprocessing recipes against their recorded raw and binary
probabilities before the two full-face candidate fits are allowed to proceed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, f1_score

from scripts.stat_tail_moment_ablation_r03 import fit_preprocessing, transform
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency
from src.tabular_pipeline import assemble, cleaned_geometry


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def target_array(frame):
    values = frame[TARGET_COLUMNS].to_numpy(dtype="f8")
    if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        raise ValueError("Labels must be finite binary values before casting")
    return values.astype("i1")


def load_stat_cache(path, ids, expected_schema=None):
    with np.load(path, allow_pickle=False) as value:
        names = value["feature_names"].astype(str).tolist()
        features = np.asarray(value["features"])
        if (value["item_id"].astype(str).tolist() != ids or features.shape != (len(ids), len(names))
                or len(names) != len(set(names)) or not np.isfinite(features).all()):
            raise ValueError("Stat cache ID/schema/finite contract: " + str(path))
        if expected_schema is not None and value["schema_version"].item() != expected_schema:
            raise ValueError("Unexpected stat cache schema: " + str(path))
        return names, features.copy()


def quality_metrics(labels, probabilities, binary, recipe):
    reconciled = enforce_quality_consistency(
        probabilities.astype("f8"), recipe["quality"]["alpha"], recipe["quality"]["rule"]
    )[:, -1]
    return {
        "metrics": competition_score(labels, binary),
        "quality_ap_raw": float(average_precision_score(labels[:, -1], probabilities[:, -1])),
        "quality_ap_reconciled": float(average_precision_score(labels[:, -1], reconciled)),
        "per_label": {
            label: {
                "f1": float(f1_score(labels[:, j], binary[:, j], zero_division=0)),
                "ap_raw": float(average_precision_score(labels[:, j], probabilities[:, j])),
            }
            for j, label in enumerate(TARGET_COLUMNS)
        },
    }


def frame_with_stat(base, names, matrix):
    if matrix.shape != (len(base), len(names)) or not set(names).issubset(base.columns):
        raise ValueError("Stat replacement matrix incompatible with assembled base")
    frame = base.copy()
    frame.loc[:, names] = matrix
    return frame


def stored_record(records, arm, seed):
    return next(item for item in records if item["arm"] == arm and item["seed"] == seed)


def replay_controls(cfg, parts, labels, frames, control_predictions):
    """Verify all saved models, recipes, raw probabilities and binaries exactly."""
    history = json.loads(Path(cfg["control_results"]).read_text())
    records = history["records"]
    archive = np.load(control_predictions, allow_pickle=False)
    expected_ids = {"train_ids": parts["train"], "cal_ids": parts["calibration"], "screen_ids": parts["screen"]}
    for key, ids in expected_ids.items():
        if archive[key].astype(str).tolist() != ids:
            raise ValueError("Recorded control IDs differ: " + key)
    if not np.array_equal(archive["cal_labels"], labels["calibration"]) or not np.array_equal(archive["screen_labels"], labels["screen"]):
        raise ValueError("Recorded control labels differ")
    replay = []
    for arm in ("raw_v2", "canonical_v2"):
        for seed in cfg["seeds"]:
            record = stored_record(records, arm, seed)
            prep_path, model_path = Path(record["preprocessing_path"]), Path(record["model_path"])
            if sha(prep_path) != record["preprocessing_sha256"] or sha(model_path) != record["model_sha256"]:
                raise ValueError("Saved control hash differs: " + arm + str(seed))
            recipe = json.loads(prep_path.read_text())
            model = CatBoostClassifier(); model.load_model(model_path)
            maximum = 0.0
            for part, suffix in (("calibration", "p_cal"), ("screen", "p_screen")):
                got = np.asarray(model.predict_proba(transform(frames[arm].loc[parts[part]], recipe)))
                prior = archive[f"{arm}_seed{seed}_{suffix}"]
                maximum = max(maximum, float(np.abs(got - prior).max()))
                if not np.array_equal(got, prior):
                    raise AssertionError("Saved control raw probability replay failed: " + arm + str(seed))
            prior_binary = archive[f"{arm}_seed{seed}_b_screen"]
            replay_binary = apply_block_calibration_v2(
                archive[f"{arm}_seed{seed}_p_screen"], archive[f"{arm}_seed{seed}_p_screen"][:, :10], record["calibration"]
            )
            if not np.array_equal(replay_binary, prior_binary):
                raise AssertionError("Saved control binary replay failed: " + arm + str(seed))
            measured = quality_metrics(labels["screen"], archive[f"{arm}_seed{seed}_p_screen"], prior_binary, record["calibration"])
            if abs(measured["metrics"]["score"] - record["metrics"]["score"]) > 1e-12:
                raise AssertionError("Saved control score replay failed: " + arm + str(seed))
            replay.append({"arm": arm, "seed": seed, "raw_probability_replay_max_abs": maximum,
                           "binary_exact": True, "score_exact": True, **measured})
    return archive, replay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    expected_model = {"loss_function": "MultiLogloss", "iterations": 300, "depth": 6, "learning_rate": .05,
                      "l2_leaf_reg": 10, "thread_count": 4, "verbose": False, "allow_writing_files": False}
    if cfg["seeds"] != [42, 43] or cfg["model"] != expected_model:
        raise ValueError("Fixed two-fit MultiLogloss recipe required")
    out, models = Path(cfg["output"]), Path(cfg["models"])
    if out.exists() or models.exists():
        raise FileExistsError("Fresh candidate paths required")
    required_pins = {
        "scripts/benchmark_full_triangle_matched_head.py", "scripts/stat_tail_moment_ablation_r03.py",
        "src/tabular_pipeline.py", "src/config.py", "src/block_calibration_v2.py", "src/calibration_thresholds.py",
        "src/metrics.py", cfg["manifest"], cfg["labels"], cfg["raw_v2"], cfg["canonical_v2"],
        cfg["full_features"], cfg["full_complete"], cfg["control_predictions"], cfg["control_results"],
        cfg["raw_preprocessing"], cfg["canonical_preprocessing"],
        *[str(Path(cfg["data_root"]) / ("train_" + name + ".csv")) for name in ("features", "topology", "stat_v1")],
        *[str(Path("experiments/geometry/models/20260910_stat_canonical_screen_r01") / (arm + "_seed" + str(seed) + ".cbm"))
          for arm in ("raw_v2", "canonical_v2") for seed in cfg["seeds"]],
    }
    if not required_pins.issubset(cfg["input_sha256"]):
        raise ValueError("Required provenance pins missing: " + repr(sorted(required_pins - set(cfg["input_sha256"]))))
    for path, expected in cfg["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError("Pinned input changed: " + path)
    marker = json.loads(Path(cfg["full_complete"]).read_text())
    if (marker.get("status") != "completed" or marker.get("rows") != 3074 or marker.get("columns") != 127
            or marker.get("labels_read") is not False or marker.get("features_sha256") != sha(cfg["full_features"])):
        raise ValueError("Full-triangle extraction is not completed/pinned")
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    parts = {key: manifest["parts"][key]["ids"] for key in ("train", "calibration", "screen")}
    all_ids = sum(parts.values(), [])
    if list(map(len, parts.values())) != [1553, 500, 1021] or len(set(all_ids)) != 3074:
        raise ValueError("Fixed split contract")
    table = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    if not table.index.is_unique:
        raise ValueError("Duplicate label IDs")
    labels = {key: target_array(table.loc[ids]) for key, ids in parts.items()}
    canonical_names, canonical = load_stat_cache(cfg["canonical_v2"], all_ids, "stat_canonical_v2")
    raw_names, raw = load_stat_cache(cfg["raw_v2"], all_ids, "stat_global_area_v2")
    full_names, full = load_stat_cache(cfg["full_features"], all_ids)
    distribution_names = [name for name in canonical_names if name.startswith("tri_") and name not in cfg["legacy_tri_indicators"]]
    local_names = [name for name in canonical_names if name.startswith("local_")]
    if (raw_names != canonical_names or full_names != distribution_names or len(distribution_names) != 127
            or len(local_names) != 357 or len(cfg["legacy_tri_indicators"]) != 3
            or len(canonical_names) != 487 or not all(name in canonical_names for name in cfg["legacy_tri_indicators"])):
        raise ValueError("Required 127/357/3 stat-field accounting failed")
    base = cleaned_geometry(assemble(Path(cfg["data_root"]), "train")[0]).loc[all_ids]
    if base.shape != (3074, 808):
        raise ValueError("Expected 808 assembled geometry inputs")
    frames = {"raw_v2": frame_with_stat(base, canonical_names, raw),
              "canonical_v2": frame_with_stat(base, canonical_names, canonical)}
    candidate = canonical.copy()
    candidate[:, [canonical_names.index(name) for name in distribution_names]] = full
    frames["full_triangle"] = frame_with_stat(base, canonical_names, candidate)
    fixed = [name for name in base.columns if name not in canonical_names]
    if len(fixed) != 321 or not frames["full_triangle"][fixed].equals(base[fixed]):
        raise AssertionError("Only stat fields may be replaced")
    unchanged = [name for name in canonical_names if name not in distribution_names]
    if not np.array_equal(candidate[:, [canonical_names.index(x) for x in unchanged]], canonical[:, [canonical_names.index(x) for x in unchanged]]):
        raise AssertionError("Local/indicator fields changed")
    archive, control_replay = replay_controls(cfg, parts, labels, frames, cfg["control_predictions"])
    raw_prep = json.loads(Path(cfg["raw_preprocessing"]).read_text())
    if raw_prep["columns"] != json.loads(Path(cfg["canonical_preprocessing"]).read_text())["columns"] or len(raw_prep["columns"]) != 766:
        raise ValueError("Expected common raw-v2-derived 766 column mask")
    prep = dict(raw_prep)
    prep["medians"] = (frames["full_triangle"].loc[parts["train"], prep["columns"]]
                       .replace([np.inf, -np.inf], np.nan).median().fillna(0.).to_dict())
    prep["fit_ids"] = list(parts["train"])
    prep["column_selection"] = "Reused common raw-v2 train1553 mask; candidate-only train1553 medians"
    out.mkdir(parents=True); models.mkdir(parents=True)
    prep_path = models / "full_triangle_preprocessing.json"
    prep_path.write_text(json.dumps(prep, indent=2) + "\n")
    x = {key: transform(frames["full_triangle"].loc[rows], prep) for key, rows in parts.items()}
    records, saved = [], {}
    started = time.monotonic()
    for seed in cfg["seeds"]:
        model = CatBoostClassifier(**cfg["model"], random_seed=seed)
        model.fit(x["train"], labels["train"])
        model_path = models / f"full_triangle_seed{seed}.cbm"
        model.save_model(model_path)
        pcal, pscreen = np.asarray(model.predict_proba(x["calibration"])), np.asarray(model.predict_proba(x["screen"]))
        restored = CatBoostClassifier(); restored.load_model(model_path)
        restored_prep = json.loads(prep_path.read_text())
        replay_cal = np.asarray(restored.predict_proba(transform(frames["full_triangle"].loc[parts["calibration"]], restored_prep)))
        replay_screen = np.asarray(restored.predict_proba(transform(frames["full_triangle"].loc[parts["screen"]], restored_prep)))
        if (not np.array_equal(pcal, replay_cal) or not np.array_equal(pscreen, replay_screen)
                or pcal.shape != labels["calibration"].shape or pscreen.shape != labels["screen"].shape):
            raise AssertionError("Candidate saved-model replay/schema failed")
        calibration = fit_block_calibration_v2(labels["calibration"], pcal, pcal[:, :10])
        binary = apply_block_calibration_v2(pscreen, pscreen[:, :10], calibration)
        replay_binary = apply_block_calibration_v2(replay_screen, replay_screen[:, :10], calibration)
        if not np.array_equal(binary, replay_binary):
            raise AssertionError("Candidate calibrated-binary replay failed")
        measured = quality_metrics(labels["screen"], pscreen, binary, calibration)
        record = {"arm": "full_triangle", "seed": seed, "columns": len(prep["columns"]), "tree_count": model.tree_count_,
                  "calibration": calibration, "model_path": str(model_path), "model_sha256": sha(model_path),
                  "preprocessing_path": str(prep_path), "preprocessing_sha256": sha(prep_path),
                  "saved_model_and_preprocessing_replay_max_abs": {"calibration": 0., "screen": 0., "binary_exact": True}, **measured}
        records.append(record); saved[f"full_triangle_seed{seed}_p_cal"] = pcal; saved[f"full_triangle_seed{seed}_p_screen"] = pscreen; saved[f"full_triangle_seed{seed}_b_screen"] = binary.astype("u1")
        (out / "partial_results.json").write_text(json.dumps({"candidate_records": records, "control_replay": control_replay}, indent=2) + "\n")
        print(json.dumps({"seed": seed, "score": measured["metrics"]["score"], "seconds": time.monotonic() - started}), flush=True)
    np.savez_compressed(out / "predictions.npz", train_ids=np.asarray(parts["train"]), cal_ids=np.asarray(parts["calibration"]), screen_ids=np.asarray(parts["screen"]), cal_labels=labels["calibration"], screen_labels=labels["screen"], **saved)
    comparisons = []
    for seed in cfg["seeds"]:
        candidate_record = stored_record(records, "full_triangle", seed)
        for control_arm in ("raw_v2", "canonical_v2"):
            control_record = stored_record(control_replay, control_arm, seed)
            comparisons.append({"seed": seed, "candidate_minus": control_arm,
                                "score_delta": candidate_record["metrics"]["score"] - control_record["metrics"]["score"],
                                "quality_ap_raw_delta": candidate_record["quality_ap_raw"] - control_record["quality_ap_raw"],
                                "quality_ap_reconciled_delta": candidate_record["quality_ap_reconciled"] - control_record["quality_ap_reconciled"],
                                "quality_points_delta": 10 * (candidate_record["metrics"]["quality_f1"] - control_record["metrics"]["quality_f1"]),
                                "defect_points_delta": 10 * (candidate_record["metrics"]["artefacts_f1"] - control_record["metrics"]["artefacts_f1"])})
    result = {"status": "completed", "fits": 2, "candidate_records": records, "saved_control_replay": control_replay,
              "comparisons": comparisons, "feature_accounting": {"full_triangle_nonlocal_replaced": distribution_names,
                  "full_triangle_nonlocal_count": 127, "canonical_local_kept_count": 357,
                  "legacy_tri_indicator_kept": cfg["legacy_tri_indicators"], "other_assembled_inputs_kept_count": 321,
                  "common_raw_v2_derived_model_columns": len(prep["columns"])},
              "seconds": time.monotonic() - started, "config_sha256": sha(args.config), "input_sha256": cfg["input_sha256"],
              "predictions_sha256": sha(out / "predictions.npz"),
              "limitations": ["Resource-matched reused development screen; no held-out selection or production claim.",
                              "Controls are saved-model replays, not refits. Candidate-only medians are train1553-only.",
                              "Raw and reconciled quality AP are reported separately because calibration can change quality probabilities."]}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
