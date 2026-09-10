"""Independent CPU verifier for frozen SupCon/BCE transfer to remaining5890."""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_profile_supcon_frozen5890_r01 import (  # noqa: E402
    ARMS, SEEDS, predict, read_ids, views, verify_known_prefix,
)
from scripts.evaluate_dino_dense_depth_extended import transform_geometry  # noqa: E402
from src.block_calibration_v2 import apply_block_calibration_v2  # noqa: E402
from src.config import TARGET_COLUMNS  # noqa: E402
from src.metrics import enforce_quality_consistency  # noqa: E402
from src.nested_seven_contract import ids_sha256  # noqa: E402
from src.profile_supcon_head import ProfileSupConHead  # noqa: E402
from src.tabular_pipeline import assemble, cleaned_geometry  # noqa: E402


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manual_metrics(y, binary):
    y, binary = np.asarray(y, bool), np.asarray(binary, bool)
    tp, fp, fn = (y & binary).sum(0), ((~y) & binary).sum(0), (y & (~binary)).sum(0)
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(11, float), where=denominator > 0)
    support = y[:, :10].sum(0)
    weighted = float(np.dot(f1[:10], support) / support.sum())
    score = {"quality_f1": float(f1[-1]), "artefacts_f1": weighted,
             "score": float(10 * f1[-1] + 10 * weighted)}
    return score, f1, tp, fp, fn


def bootstrap(y, reference, candidate, replicates, bootstrap_seed):
    rng, totals, quality, defects = np.random.default_rng(bootstrap_seed), [], [], []
    for _ in range(replicates):
        index = rng.integers(0, len(y), len(y))
        candidate_score = manual_metrics(y[index], candidate[index])[0]
        reference_score = manual_metrics(y[index], reference[index])[0]
        quality.append(10 * (candidate_score["quality_f1"] - reference_score["quality_f1"]))
        defects.append(10 * (candidate_score["artefacts_f1"] - reference_score["artefacts_f1"]))
        totals.append(candidate_score["score"] - reference_score["score"])
    return {"n": replicates, "bootstrap_seed": bootstrap_seed,
            "score_delta_mean": float(np.mean(totals)), "score_delta_ci95": np.quantile(totals, [.025, .975]).tolist(),
            "quality_contribution_mean": float(np.mean(quality)), "quality_contribution_ci95": np.quantile(quality, [.025, .975]).tolist(),
            "weighted_defect_contribution_mean": float(np.mean(defects)), "weighted_defect_contribution_ci95": np.quantile(defects, [.025, .975]).tolist(),
            "conditional_fixed_predictions": True}


def terminal_gate(output):
    names = {"raw_all_four_before_labels.npz", "binaries_all_four_before_labels.npz",
             "frozen_records_before_labels.json", "prediction_complete_before_labels.json",
             "predictions.npz", "results.json"}
    if not all((output / name).is_file() for name in names):
        raise RuntimeError("frozen5890 producer is not terminal")
    if {path.name for path in output.iterdir() if path.is_file()} != names:
        raise RuntimeError("unexpected terminal file set")
    result = json.loads((output / "results.json").read_text())
    manifest = json.loads((output / "prediction_complete_before_labels.json").read_text())
    expected_stage = "all four frozen raw/binaries and two diagnostic binaries before target labels"
    if result.get("status") != "completed" or result.get("rows") != 5890 or len(result.get("records", [])) != 4:
        raise RuntimeError("terminal result schema")
    if manifest.get("stage") != expected_stage or manifest.get("rows") != 5890 or len(manifest.get("records", [])) != 4:
        raise RuntimeError("pre-target manifest schema")
    return result, manifest


def main(spec_path):
    spec = json.loads(spec_path.read_text())
    config_path = ROOT / spec["run_config"]
    config = json.loads(config_path.read_text())
    output = ROOT / config["output"]
    # Target columns remain unopened until terminal evidence and every replay check pass.
    primary, manifest = terminal_gate(output)
    if spec.get("run_config_sha256") is None or spec.get("runner_sha256") is None:
        raise RuntimeError("auditor awaits final Terra producer pins")
    assert sha(config_path) == spec["run_config_sha256"]
    assert sha(ROOT / spec["runner"]) == spec["runner_sha256"]
    assert primary["config_sha256"] == manifest["config_sha256"] == sha(config_path)
    assert primary["input_sha256"] == config["input_sha256"]
    assert "depth4" not in json.dumps(config).lower()
    for path, digest in config["input_sha256"].items():
        assert sha(ROOT / path) == digest, path

    parts = json.loads((ROOT / config["manifest"]).read_text())["parts"]
    train, calibration, screen = [list(map(str, parts[key]["ids"])) for key in ("train", "calibration", "screen")]
    known = train + calibration + screen
    canonical = read_ids(ROOT / config["labels"])
    known_set = set(known)
    remaining = [item for item in canonical if item not in known_set]
    assert [len(train), len(calibration), len(screen)] == [1553, 500, 1021]
    assert len(canonical) == len(set(canonical)) == 8964
    assert len(known) == len(known_set) == 3074 and len(remaining) == len(set(remaining)) == 5890
    assert not known_set.intersection(remaining)
    assert manifest["ordered_ids_sha256"] == ids_sha256(remaining)
    assert config["seeds"] == list(SEEDS) == [42, 43] and config["arms"] == list(ARMS)
    assert config["threads"] == 4 and config["interop_threads"] == 1 and config["batch_size"] == 64

    raw_path, binary_path = output / "raw_all_four_before_labels.npz", output / "binaries_all_four_before_labels.npz"
    record_path = output / "frozen_records_before_labels.json"
    assert primary["raw_sha256"] == manifest["raw_sha256"] == sha(raw_path)
    assert primary["binaries_sha256"] == manifest["binaries_sha256"] == sha(binary_path)
    assert primary["prediction_manifest_sha256"] == sha(output / "prediction_complete_before_labels.json")
    records = json.loads(record_path.read_text())
    assert records == primary["records"] == manifest["records"] and len(records) == 4

    source_config = json.loads((ROOT / config["source_config"]).read_text())
    assert config["source_config_sha256"] == sha(ROOT / config["source_config"])
    scaler = json.loads((ROOT / config["source_preprocessing"]).read_text())
    assert scaler["fit_ids_sha256"] == ids_sha256(train)
    source_runs = json.loads((ROOT / config["source_training_runs"]).read_text())
    source_run_map = {(row["seed"], row["arm"]): row for row in source_runs}
    recipes = json.loads((ROOT / config["source_recipes"]).read_text())
    recipe_map = {(row["seed"], row["arm"]): row["recipe"] for row in recipes}
    expected_arms = {(seed, arm) for seed in SEEDS for arm in ARMS}
    assert set(source_run_map) == set(recipe_map) == expected_arms

    replay_ids, ids = calibration[:64], calibration[:64] + remaining
    dino = views(ROOT / config["dino_cache"], ROOT / config["dino_ids"], ids, 1536)
    siglip = views(ROOT / config["siglip_cache"], ROOT / config["siglip_ids"], ids, 2304)
    visual = torch.from_numpy((np.concatenate([dino, siglip], axis=-1) / np.sqrt(2.0)).astype(np.float32))
    frame = cleaned_geometry(assemble(ROOT / config["data_root"], "train")[0])
    geometry = torch.from_numpy(np.asarray(transform_geometry(frame, ids, scaler), dtype=np.float32))
    assert visual.dtype == geometry.dtype == torch.float32
    assert torch.isfinite(visual).all() and torch.isfinite(geometry).all()
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)

    with np.load(ROOT / config["source_predictions"], allow_pickle=False) as archive:
        source = {key: archive[key].copy() for key in archive.files}
    assert source["item_id"].astype(str).tolist() == calibration + screen
    with np.load(raw_path, allow_pickle=False) as archive:
        raw = {key: archive[key].copy() for key in archive.files}
    with np.load(binary_path, allow_pickle=False) as archive:
        binaries = {key: archive[key].copy() for key in archive.files}
    expected_raw = {"item_id"} | {f"{arm}_seed{seed}_raw" for seed in SEEDS for arm in ARMS}
    diagnostic_keys = {f"bce_quality_supcon_defects_seed{seed}" for seed in SEEDS}
    expected_binary = {"item_id"} | {f"{arm}_seed{seed}_binary" for seed in SEEDS for arm in ARMS} | diagnostic_keys
    assert set(raw) == expected_raw and set(binaries) == expected_binary
    assert raw["item_id"].astype(str).tolist() == remaining and np.array_equal(binaries["item_id"], raw["item_id"])
    assert all(raw[key].shape == (5890, 11) and raw[key].dtype == np.float32 and np.isfinite(raw[key]).all()
               for key in expected_raw - {"item_id"})
    assert all(binaries[key].shape == (5890, 11) and binaries[key].dtype == np.int8
               for key in expected_binary - {"item_id"})

    replay_records, standalone_binary = [], {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{arm}_seed{seed}"
            record = next(row for row in records if row["training_seed"] == seed and row["arm"] == arm)
            checkpoint_path = ROOT / config["models"] / f"{key}.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            source_run = source_run_map[(seed, arm)]
            assert record["checkpoint"] == str(checkpoint_path.relative_to(ROOT))
            assert record["checkpoint_sha256"] == sha(checkpoint_path) == source_run["checkpoint_sha256"]
            assert checkpoint["seed"] == seed and checkpoint["arm"] == arm and checkpoint["epochs"] == 40 and checkpoint["updates"] == 1000
            assert source_run["updates"] == 1000
            assert checkpoint["training_ids"] == train and checkpoint["calibration_ids"] == calibration and checkpoint["screen_ids"] == screen
            assert checkpoint["config_sha256"] == config["source_config_sha256"]
            assert checkpoint["geometry_preprocessing"] == scaler
            assert record["recipe"] == recipe_map[(seed, arm)]
            model = ProfileSupConHead(width=256); model.load_state_dict(checkpoint["model"], strict=True)
            replay = predict(model, visual, geometry)
            verify_known_prefix(replay[:64], source[key + "_raw"][:64])
            assert np.array_equal(replay[64:], raw[key + "_raw"])
            assert record["known64_replay_exact"] is True and record["known64_replay_max_abs"] == 0.0
            binary = apply_block_calibration_v2(replay[64:], replay[64:, :10], recipe_map[(seed, arm)])
            assert binary.dtype == np.int8 and np.array_equal(binary, binaries[key + "_binary"])
            standalone_binary[(seed, arm)] = binary
            replay_records.append({"training_seed": seed, "arm": arm, "checkpoint_sha256": sha(checkpoint_path),
                                   "known64_and_all5890_raw_exact": True, "saved_recipe_binary_exact": True})

    splices = {}
    for seed in SEEDS:
        key = f"bce_quality_supcon_defects_seed{seed}"
        diagnostic = binaries[key]
        bce = standalone_binary[(seed, "bce_two_forward")]
        supcon = standalone_binary[(seed, "supcon_profile")]
        assert np.array_equal(diagnostic[:, -1], bce[:, -1])
        assert np.array_equal(diagnostic[:, :10], supcon[:, :10])
        digest = hashlib.sha256(diagnostic.tobytes()).hexdigest()
        assert manifest["two_model_diagnostics"][key]["binary_sha256"] == digest
        expected_definition = "BCE-two-forward final quality binary + SupCon-profile final ten defect binaries, same training seed"
        assert manifest["two_model_diagnostics"][key]["definition"] == expected_definition
        splices[seed] = diagnostic

    with np.load(output / "predictions.npz", allow_pickle=False) as archive:
        predictions = {key: archive[key].copy() for key in archive.files}
    assert set(predictions) == expected_raw | (expected_binary - {"item_id"})
    assert all(np.array_equal(predictions[key], value) for key, value in raw.items())
    assert all(np.array_equal(predictions[key], value) for key, value in binaries.items() if key != "item_id")

    # All four raw/binaries and both splices are fixed before target columns open here.
    label_table = pd.read_csv(ROOT / config["labels"], dtype={"item_id": str},
                              usecols=["item_id", *TARGET_COLUMNS]).set_index("item_id")
    assert not label_table.index.duplicated().any()
    y = label_table.loc[remaining, TARGET_COLUMNS].to_numpy()
    assert y.shape == (5890, 11) and np.isin(y, [0, 1]).all()
    y = y.astype(np.int8)

    audited_metrics = {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{arm}_seed{seed}"
            probability, binary, recipe = raw[key + "_raw"], standalone_binary[(seed, arm)], recipe_map[(seed, arm)]
            score, f1, tp, fp, fn = manual_metrics(y, binary)
            stored = primary["metrics"][key]
            assert all(abs(score[name] - stored["score"][name]) <= 1e-12 for name in score)
            assert np.allclose(f1, stored["f1"], rtol=0, atol=1e-15)
            assert np.array_equal(tp, stored["tp"]) and np.array_equal(fp, stored["fp"]) and np.array_equal(fn, stored["fn"])
            assert np.array_equal(average_precision_score(y, probability, average=None), stored["raw_ap"])
            reconciled = enforce_quality_consistency(probability, recipe["quality"]["alpha"], recipe["quality"]["rule"])
            assert np.array_equal(average_precision_score(y, reconciled, average=None), stored["reconciled_ap"])
            audited_metrics[key] = {"score": score, "f1": f1.tolist(), "tp": tp.tolist(), "fp": fp.tolist(), "fn": fn.tolist()}

    comparisons, splice_metrics = {}, {}
    assert len(primary["comparisons"]) == 2
    for seed in SEEDS:
        supcon_key, bce_key = f"supcon_profile_seed{seed}", f"bce_two_forward_seed{seed}"
        supcon_score, bce_score = audited_metrics[supcon_key]["score"], audited_metrics[bce_key]["score"]
        stored = next(row for row in primary["comparisons"] if row["training_seed"] == seed)
        assert stored["comparison"] == "supcon_profile-bce_two_forward"
        assert abs((supcon_score["score"] - bce_score["score"]) - stored["score_delta"]) <= 1e-12
        assert abs((supcon_score["quality_f1"] - bce_score["quality_f1"]) - stored["quality_f1_delta"]) <= 1e-12
        assert abs((supcon_score["artefacts_f1"] - bce_score["artefacts_f1"]) - stored["weighted_defect_f1_delta"]) <= 1e-12
        bootstrap_seed = spec["bootstrap_seed"] + seed
        comparisons[str(seed)] = {"training_seed": seed, "bootstrap_seed": bootstrap_seed,
                                  "score_delta": supcon_score["score"] - bce_score["score"],
                                  "bootstrap": bootstrap(y, standalone_binary[(seed, "bce_two_forward")],
                                                         standalone_binary[(seed, "supcon_profile")],
                                                         spec["bootstrap_replicates"], bootstrap_seed)}
        splice_score, splice_f1, tp, fp, fn = manual_metrics(y, splices[seed])
        diagnostic_key = f"bce_quality_supcon_defects_seed{seed}"
        stored_splice = primary["fixed_bce_quality_supcon_defect_diagnostic"][diagnostic_key]
        assert stored_splice["binary_sha256"] == manifest["two_model_diagnostics"][diagnostic_key]["binary_sha256"] == hashlib.sha256(splices[seed].tobytes()).hexdigest()
        assert all(abs(splice_score[name] - stored_splice["metrics"]["score"][name]) <= 1e-12 for name in splice_score)
        assert np.allclose(splice_f1, stored_splice["metrics"]["f1"], rtol=0, atol=1e-15)
        assert np.array_equal(tp, stored_splice["metrics"]["tp"])
        assert np.array_equal(fp, stored_splice["metrics"]["fp"])
        assert np.array_equal(fn, stored_splice["metrics"]["fn"])
        assert abs((splice_score["score"] - bce_score["score"]) -
                   10 * (audited_metrics[supcon_key]["score"]["artefacts_f1"] - bce_score["artefacts_f1"])) <= 1e-12
        splice_bootstrap_seed = spec["bootstrap_seed"] + seed
        splice_bootstrap = bootstrap(y, standalone_binary[(seed, "bce_two_forward")], splices[seed],
                                     spec["bootstrap_replicates"], splice_bootstrap_seed)
        assert splice_bootstrap["quality_contribution_mean"] == 0.0
        assert splice_bootstrap["quality_contribution_ci95"] == [0.0, 0.0]
        splice_metrics[str(seed)] = {"training_seed": seed, "bootstrap_seed": splice_bootstrap_seed,
                                     "two_model_diagnostic": True, "score": splice_score, "f1": splice_f1.tolist(),
                                     "tp": tp.tolist(), "fp": fp.tolist(), "fn": fn.tolist(),
                                     "same_quality_as_bce_exact": True, "same_ten_defects_as_supcon_exact": True,
                                     "delta_vs_bce": splice_score["score"] - bce_score["score"],
                                     "weighted_defect_contribution_vs_bce": 10 * (splice_score["artefacts_f1"] - bce_score["artefacts_f1"]),
                                     "same_draw_bootstrap_vs_bce": splice_bootstrap}

    assert sha(raw_path) == manifest["raw_sha256"] and sha(binary_path) == manifest["binaries_sha256"]
    result = {"status": "passed", "rows": 5890, "records": replay_records,
              "standalone_metrics": audited_metrics, "standalone_comparisons": comparisons,
              "fixed_two_model_splice_metrics": splice_metrics,
              "saved_source_geometry_scaler_checked_without_refit": True,
              "all_predictions_and_splices_fixed_before_targets": True,
              "limitations": ["Conditional bootstrap on reused historical/development labels.",
                              "Two-model splices have binary-only metrics and no raw/reconciled AP claim."]}
    (spec_path.parent / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
