"""Frozen six-model completion audit: deterministic CPU replay, targets opened last."""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_pointnext_frozen_extended5890_r01 import (  # noqa: E402
    ARMS, SEEDS, apply_saved, args_for, cache_rows, load_point_root,
    normalize_saved, predict, read_ids, required_point_paths,
)
from scripts.evaluate_dino_dense_depth_extended import transform_geometry  # noqa: E402
from src.block_calibration_v2 import apply_block_calibration_v2  # noqa: E402
from src.config import TARGET_COLUMNS  # noqa: E402
from src.metrics import enforce_quality_consistency  # noqa: E402
from src.nested_seven_contract import ids_sha256  # noqa: E402
from src.pointnext_local_residual_head import PointNeXtLocalResidualHead  # noqa: E402
from src.tabular_pipeline import assemble, cleaned_geometry  # noqa: E402


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manual_metrics(y, binary):
    y, binary = np.asarray(y, bool), np.asarray(binary, bool)
    tp = (y & binary).sum(0)
    fp = ((~y) & binary).sum(0)
    fn = (y & (~binary)).sum(0)
    denominator = 2 * tp + fp + fn
    label_f1 = np.divide(2 * tp, denominator, out=np.zeros(11, float), where=denominator > 0)
    support = y[:, :10].sum(0)
    defect_f1 = float(np.dot(label_f1[:10], support) / support.sum())
    score = {"quality_f1": float(label_f1[-1]), "artefacts_f1": defect_f1,
             "score": float(10 * label_f1[-1] + 10 * defect_f1)}
    return score, label_f1, tp, fp, fn


def validate_prediction_arrays(probability, binary, rows):
    assert probability.shape == (rows, 11) and probability.dtype == np.float32
    assert np.isfinite(probability).all() and (probability >= 0).all() and (probability <= 1).all()
    # apply_block_calibration_v2 explicitly returns int8, not bool.
    assert binary.shape == (rows, 11) and binary.dtype == np.int8
    assert np.isin(binary, [0, 1]).all()


def bootstrap(y, reference, candidate, replicates, seed):
    rng, values = np.random.default_rng(seed), []
    for _ in range(replicates):
        index = rng.integers(0, len(y), len(y))
        values.append(manual_metrics(y[index], candidate[index])[0]["score"] -
                      manual_metrics(y[index], reference[index])[0]["score"])
    return {"n": replicates, "seed": seed, "mean": float(np.mean(values)),
            "ci95": np.quantile(values, [.025, .975]).tolist(),
            "conditional_fixed_predictions": True}


def terminal_gate(output):
    names = {"raw_all_six_before_labels.npz", "binaries_all_six_before_labels.npz",
             "frozen_records_before_labels.json", "prediction_complete_before_labels.json", "results.json"}
    if not all((output / name).is_file() for name in names):
        raise RuntimeError("model producer is not terminal")
    if {path.name for path in output.iterdir() if path.is_file()} != names:
        raise RuntimeError("unexpected or incomplete terminal output file set")
    result = json.loads((output / "results.json").read_text())
    manifest = json.loads((output / "prediction_complete_before_labels.json").read_text())
    if result.get("status") != "completed" or result.get("rows") != 5890:
        raise RuntimeError("terminal result schema")
    if manifest.get("status") != "completed" or manifest.get("stage") != "all_predictions_before_targets" or manifest.get("rows") != 5890:
        raise RuntimeError("pre-label prediction manifest schema")
    return result, manifest


def main(spec_path):
    spec = json.loads(spec_path.read_text())
    config_path = ROOT / spec["run_config"]
    config = json.loads(config_path.read_text())
    output = ROOT / config["output"]

    # This barrier precedes any label target-column extraction.
    primary, frozen_manifest = terminal_gate(output)
    if spec.get("run_config_sha256") is None:
        raise RuntimeError("independent audit config awaits final producer config pin")
    assert sha(config_path) == spec["run_config_sha256"]
    assert sha(ROOT / spec["runner"]) == spec["runner_sha256"]
    assert primary["config_sha256"] == frozen_manifest["config_sha256"] == sha(config_path)
    assert primary["input_sha256"] == config["input_sha256"]
    for path, digest in config["input_sha256"].items():
        assert sha(ROOT / path) == digest, path

    parts = json.loads((ROOT / config["manifest"]).read_text())["parts"]
    train, calibration, screen = [list(map(str, parts[key]["ids"])) for key in ("train", "calibration", "screen")]
    known = train + calibration + screen
    canonical = read_ids(ROOT / config["labels"])
    known_set = set(known)
    extended = [item for item in canonical if item not in known_set]
    assert [len(train), len(calibration), len(screen)] == [1553, 500, 1021]
    assert len(canonical) == len(set(canonical)) == 8964
    assert len(known) == len(known_set) == 3074 and len(extended) == len(set(extended)) == 5890
    assert not known_set.intersection(extended)
    assert frozen_manifest["ordered_ids_sha256"] == ids_sha256(extended)

    expected_prelabel = {"raw_all_six_before_labels.npz", "binaries_all_six_before_labels.npz", "frozen_records_before_labels.json"}
    assert set(frozen_manifest["files_sha256"]) == expected_prelabel
    for name, digest in frozen_manifest["files_sha256"].items():
        assert sha(output / name) == digest, name
    assert primary["raw_sha256"] == sha(output / "raw_all_six_before_labels.npz")
    assert primary["binaries_sha256"] == sha(output / "binaries_all_six_before_labels.npz")
    assert primary["prediction_manifest_sha256"] == sha(output / "prediction_complete_before_labels.json")
    records = json.loads((output / "frozen_records_before_labels.json").read_text())
    assert len(records) == 6 and primary["records"] == frozen_manifest["records"] == records

    preprocessing = json.loads((ROOT / config["source_preprocessing"]).read_text())
    recipes = json.loads((ROOT / config["source_recipes"]).read_text())
    assert frozen_manifest["source_preprocessing_sha256"] == sha(ROOT / config["source_preprocessing"])
    assert frozen_manifest["source_recipes_sha256"] == sha(ROOT / config["source_recipes"])
    recipe_map = {(int(row["seed"]), row["arm"]): row["recipe"] for row in recipes}
    assert set(recipe_map) == {(seed, arm) for seed in SEEDS for arm in ARMS}

    replay_ids = calibration[:64]
    source_config = json.loads((ROOT / config["source_config"]).read_text())
    old_hashes = source_config["point_artifacts_sha256"]
    old_root = ROOT / source_config["point_root"]
    old_points, _ = load_point_root(old_root, known, replay_ids,
                                    old_hashes[str(Path(source_config["point_root"]) / "complete.json")],
                                    {path: old_hashes[path] for path in required_point_paths(Path(source_config["point_root"]))})
    assert config["extended_point_complete_sha256"] is not None
    assert config["extended_point_artifacts_sha256"] is not None
    new_points, point_meta = load_point_root(config["extended_point_root"], extended, extended,
                                             config["extended_point_complete_sha256"],
                                             config["extended_point_artifacts_sha256"])
    assert point_meta["rows"] == 5890 and point_meta["labels_read"] is False
    points = {key: np.concatenate([old_points[key], new_points[key]], axis=0) for key in old_points}
    ids = replay_ids + extended

    dino = cache_rows(ROOT / config["dino_cache"], ROOT / config["dino_ids"], ids, 1536)
    siglip = cache_rows(ROOT / config["siglip_cache"], ROOT / config["siglip_ids"], ids, 2304)
    views = (np.concatenate([dino, siglip], axis=-1) / np.sqrt(2.0)).astype(np.float32)
    point_state, geometry_state = preprocessing["point"], preprocessing["geometry"]
    assert point_state["fit_ids_sha256"] == geometry_state["fit_ids_sha256"] == ids_sha256(train)
    geometry_frame = cleaned_geometry(assemble(ROOT / config["data_root"], "train")[0])
    geometry = transform_geometry(geometry_frame, ids, geometry_state)
    # Deliberately applies the saved producer normalization; no scaler is fitted here.
    local, mean, xyz, native_global, mask = normalize_saved(points, point_state)
    tensors = {"views": torch.from_numpy(views), "geometry": torch.from_numpy(geometry),
               "local": torch.from_numpy(local), "mean": torch.from_numpy(mean),
               "xyz": torch.from_numpy(xyz), "global": torch.from_numpy(native_global),
               "mask": torch.from_numpy(mask)}
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    with np.load(ROOT / config["source_predictions"], allow_pickle=False) as source_npz:
        source_raw = {key: source_npz[key].copy() for key in source_npz.files}
    assert source_raw["item_id"].astype(str).tolist()[:64] == replay_ids
    with np.load(output / "raw_all_six_before_labels.npz", allow_pickle=False) as raw_npz:
        raw = {key: raw_npz[key].copy() for key in raw_npz.files}
    with np.load(output / "binaries_all_six_before_labels.npz", allow_pickle=False) as binary_npz:
        binaries = {key: binary_npz[key].copy() for key in binary_npz.files}
    expected_raw_keys = {"item_id"} | {f"{arm}_seed{seed}_raw" for seed in SEEDS for arm in ARMS}
    expected_binary_keys = {"item_id"} | {f"{arm}_seed{seed}_binary" for seed in SEEDS for arm in ARMS}
    assert set(raw) == expected_raw_keys and set(binaries) == expected_binary_keys
    assert raw["item_id"].astype(str).tolist() == extended
    assert np.array_equal(binaries["item_id"], raw["item_id"])
    for seed in SEEDS:
        for arm in ARMS:
            validate_prediction_arrays(raw[f"{arm}_seed{seed}_raw"], binaries[f"{arm}_seed{seed}_binary"], 5890)

    replay_records, by_arm = [], {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{arm}_seed{seed}"
            record = next(row for row in records if row["seed"] == seed and row["arm"] == arm)
            checkpoint_path = ROOT / config["models"] / f"{arm}_seed{seed}.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            assert sha(checkpoint_path) == config["input_sha256"][str(checkpoint_path.relative_to(ROOT))] == record["checkpoint_sha256"]
            assert record["checkpoint"] == str(checkpoint_path.relative_to(ROOT))
            assert checkpoint["seed"] == seed and checkpoint["arm"] == arm and checkpoint["epochs"] == 40
            assert checkpoint["training_ids"] == train and checkpoint["calibration_ids"] == calibration and checkpoint["screen_ids"] == screen
            assert checkpoint["config_sha256"] == sha(ROOT / config["source_config"])
            assert checkpoint["geometry_preprocessing"] == geometry_state
            assert checkpoint["point_preprocessing"] == point_state
            assert record["recipe"] == recipe_map[(seed, arm)]
            model = PointNeXtLocalResidualHead(width=256)
            model.load_state_dict(checkpoint["model"], strict=True)
            replay = predict(model, tensors, arm)
            assert np.array_equal(replay[:64], source_raw[key + "_raw"][:64])
            assert np.array_equal(replay[64:], raw[key + "_raw"])
            assert record["known64_replay_exact"] is True and record["known64_replay_max_abs"] == 0.0
            calibrated = apply_block_calibration_v2(replay[64:], replay[64:, :10], recipe_map[(seed, arm)])
            assert np.array_equal(calibrated, binaries[key + "_binary"])
            by_arm[(seed, arm)] = calibrated
            replay_records.append({"seed": seed, "arm": arm, "checkpoint_sha256": sha(checkpoint_path),
                                   "known64_and_all5890_raw_exact": True, "original_recipe_binary_exact": True})

    # Target columns are first opened after terminal, pin, and all-six replay checks.
    label_table = pd.read_csv(ROOT / config["labels"], dtype={"item_id": str},
                              usecols=["item_id", *TARGET_COLUMNS]).set_index("item_id")
    assert not label_table.index.duplicated().any()
    y = label_table.loc[extended, TARGET_COLUMNS].to_numpy()
    assert y.shape == (5890, 11) and np.isin(y, [0, 1]).all()
    y = y.astype(np.int8)

    audited_metrics = {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{arm}_seed{seed}"
            probability, binary, recipe = raw[key + "_raw"], by_arm[(seed, arm)], recipe_map[(seed, arm)]
            score, f1, tp, fp, fn = manual_metrics(y, binary)
            stored = primary["metrics"][key]
            assert all(abs(score[name] - stored["score"][name]) <= 1e-12 for name in score)
            assert np.allclose(f1, stored["label_f1"], rtol=0, atol=1e-15)
            assert np.array_equal(tp, stored["tp"]) and np.array_equal(fp, stored["fp"]) and np.array_equal(fn, stored["fn"])
            assert np.array_equal(average_precision_score(y, probability, average=None), stored["raw_ap"])
            reconciled = enforce_quality_consistency(probability, recipe["quality"]["alpha"], recipe["quality"]["rule"])
            assert np.array_equal(average_precision_score(y, reconciled, average=None), stored["reconciled_ap"])
            audited_metrics[key] = score

    comparisons = {}
    offsets = {("mean", "zero"): 0, ("local", "zero"): 100, ("local", "mean"): 200}
    assert len(primary["comparisons"]) == 6
    for seed in SEEDS:
        for (left, right), offset in offsets.items():
            delta = (manual_metrics(y, by_arm[(seed, left)])[0]["score"] -
                     manual_metrics(y, by_arm[(seed, right)])[0]["score"])
            stored = next(row for row in primary["comparisons"] if row["seed"] == seed and row["comparison"] == left + "-" + right)
            assert abs(delta - stored["score_delta"]) <= 1e-12
            assert abs((audited_metrics[f"{left}_seed{seed}"]["quality_f1"] - audited_metrics[f"{right}_seed{seed}"]["quality_f1"]) - stored["quality_f1_delta"]) <= 1e-12
            assert abs((audited_metrics[f"{left}_seed{seed}"]["artefacts_f1"] - audited_metrics[f"{right}_seed{seed}"]["artefacts_f1"]) - stored["artefacts_f1_delta"]) <= 1e-12
            comparisons[f"{left}-{right}_seed{seed}"] = {
                "delta": delta,
                "bootstrap": bootstrap(y, by_arm[(seed, right)], by_arm[(seed, left)],
                                       spec["bootstrap_replicates"], spec["bootstrap_seed"] + seed + offset),
            }

    # Confirm pre-label evidence did not change during target scoring.
    for name, digest in frozen_manifest["files_sha256"].items():
        assert sha(output / name) == digest
    audit = {"status": "passed", "rows": 5890, "records": replay_records,
             "manual_metrics": audited_metrics, "comparisons": comparisons,
             "saved_preprocessing_applied_without_refit": True,
             "normalizer_implementation_scope": "producer helper reused; no independent normalizer implementation claimed",
             "targets_opened_after_terminal_pins_and_all_six_replays": True}
    (spec_path.parent / "results.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
