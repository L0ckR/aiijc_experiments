"""Independent terminal audit for four-fit profile SupCon screen; CPU only."""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from scripts.train_profile_supcon_head_r01 import (  # noqa: E402
    ARMS, fixed_orders, load_views, predict, profile_report, read_labels,
)
from scripts.evaluate_dino_dense_depth_extended import transform_geometry  # noqa: E402
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2  # noqa: E402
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
    required = ["raw_all_four_before_calibration_labels.npz", "training_runs_before_calibration.json",
                "raw_complete_before_calibration_labels.json", "recipes_binaries_before_screen_labels.npz",
                "calibration_recipes.json", "frozen_before_screen_labels.json", "predictions.npz", "results.json"]
    if not all((output / name).is_file() for name in required):
        raise RuntimeError("four-fit producer is not terminal")
    primary = json.loads((output / "results.json").read_text())
    raw_manifest = json.loads((output / "raw_complete_before_calibration_labels.json").read_text())
    frozen_manifest = json.loads((output / "frozen_before_screen_labels.json").read_text())
    if primary.get("status") != "completed" or primary.get("fits") != 4 or len(primary.get("records", [])) != 4:
        raise RuntimeError("four-fit terminal result schema")
    if raw_manifest.get("status") != "completed" or raw_manifest.get("stage") != "all_raw_before_calibration_targets" or len(raw_manifest.get("records", [])) != 4:
        raise RuntimeError("raw pre-calibration stage schema")
    if frozen_manifest.get("records") != 4:
        raise RuntimeError("frozen pre-screen stage schema")
    return primary, raw_manifest, frozen_manifest


def main(spec_path):
    spec = json.loads(spec_path.read_text())
    config_path = ROOT / spec["run_config"]
    config = json.loads(config_path.read_text())
    output = ROOT / config["output"]

    # No calibration/screen targets are read before all four terminal stages exist.
    primary, raw_manifest, frozen_manifest = terminal_gate(output)
    models = ROOT / config["models"]
    assert sha(config_path) == spec["run_config_sha256"]
    assert sha(ROOT / spec["runner"]) == spec["runner_sha256"]
    assert sha(ROOT / spec["module"]) == spec["module_sha256"]
    assert primary["config_sha256"] == raw_manifest["config_sha256"] == sha(config_path)
    assert primary["input_sha256"] == config["input_sha256"]
    for path, digest in config["input_sha256"].items():
        assert sha(ROOT / path) == digest, path

    parts = json.loads((ROOT / config["manifest"]).read_text())["parts"]
    train, calibration, screen = [list(map(str, parts[name]["ids"])) for name in ("train", "calibration", "screen")]
    all_ids = train + calibration + screen
    assert [len(train), len(calibration), len(screen)] == [1553, 500, 1021]
    assert len(all_ids) == len(set(all_ids)) == 3074
    assert config["recipe"]["threads"] == 4 and config["recipe"]["interop_threads"] == 1
    assert config["recipe"]["batch_size"] == 64 and config["recipe"]["seeds"] == [42, 43]
    assert config["recipe"]["arms"] == list(ARMS) and config["recipe"]["epochs"] == 40

    raw_path = output / "raw_all_four_before_calibration_labels.npz"
    records_path = output / "training_runs_before_calibration.json"
    assert raw_manifest["raw_sha256"] == primary["raw_sha256"] == sha(raw_path)
    assert raw_manifest["records_sha256"] == sha(records_path)
    records = json.loads(records_path.read_text())
    assert records == raw_manifest["records"] == primary["records"] and len(records) == 4
    assert frozen_manifest["raw_sha256"] == sha(raw_path)
    frozen_path, recipe_path = output / "recipes_binaries_before_screen_labels.npz", output / "calibration_recipes.json"
    assert frozen_manifest["binaries_sha256"] == primary["frozen_sha256"] == sha(frozen_path)
    assert frozen_manifest["recipes_sha256"] == sha(recipe_path)

    # Train labels are allowed only after the complete four-fit terminal gate.
    y_train = read_labels(ROOT / config["labels"], train)
    assert np.array_equal(y_train[:, -1], (y_train[:, :10].sum(1) == 0).astype(np.int8))
    positive_weight = (((len(train) - y_train.sum(0)) / np.maximum(y_train.sum(0), 1)) ** .5).astype(np.float32)
    positive_weight = np.clip(positive_weight, .75, 6).astype(np.float32)
    assert positive_weight.shape == (11,) and np.isfinite(positive_weight).all()

    preprocessing = json.loads((ROOT / config["preprocessing"]).read_text())
    assert preprocessing["fit_ids_sha256"] == ids_sha256(train)
    dino = load_views(ROOT / config["dino_cache"], ROOT / config["dino_ids"], all_ids, 1536)
    siglip = load_views(ROOT / config["siglip_cache"], ROOT / config["siglip_ids"], all_ids, 2304)
    visual = torch.from_numpy((np.concatenate([dino, siglip], axis=-1) / np.sqrt(2.0)).astype(np.float32))
    frame = cleaned_geometry(assemble(ROOT / config["data_root"], "train")[0])
    geometry = torch.from_numpy(np.asarray(transform_geometry(frame, all_ids, preprocessing), dtype=np.float32))
    assert visual.dtype == geometry.dtype == torch.float32
    assert torch.isfinite(visual).all() and torch.isfinite(geometry).all()
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)

    with np.load(raw_path, allow_pickle=False) as archive:
        raw = {key: archive[key].copy() for key in archive.files}
    expected_raw = {"item_id"} | {f"{arm}_seed{seed}_raw" for seed in (42, 43) for arm in ARMS}
    assert set(raw) == expected_raw and raw["item_id"].astype(str).tolist() == calibration + screen
    assert all(raw[key].shape == (1521, 11) and raw[key].dtype == np.float32 and np.isfinite(raw[key]).all()
               for key in expected_raw - {"item_id"})
    eval_index = torch.arange(len(train), len(all_ids))
    replay_records = []
    for seed in (42, 43):
        order_path = output / f"seed{seed}_orders.npz"
        intended_orders = fixed_orders(seed, len(train), 40)
        with np.load(order_path, allow_pickle=False) as saved_orders:
            assert set(saved_orders.files) == {f"epoch{i}" for i in range(1, 41)}
            assert all(np.array_equal(saved_orders[f"epoch{i + 1}"], order) for i, order in enumerate(intended_orders))
        diagnostic = json.loads((output / f"seed{seed}_profile_diagnostics_train_only.json").read_text())
        assert diagnostic == profile_report(y_train, intended_orders)
        initial_path = models / f"initial_seed{seed}.pt"
        initial_sha = sha(initial_path)
        seed_records = [row for row in records if row["seed"] == seed]
        assert len(seed_records) == 2 and all(row["initial_sha256"] == initial_sha for row in seed_records)
        for arm in ARMS:
            key = f"{arm}_seed{seed}"
            record = next(row for row in seed_records if row["arm"] == arm)
            checkpoint_path = models / f"{key}.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            assert record["checkpoint"] == str(checkpoint_path.relative_to(ROOT))
            assert record["checkpoint_sha256"] == sha(checkpoint_path)
            assert checkpoint["config_sha256"] == sha(config_path)
            assert checkpoint["seed"] == seed and checkpoint["arm"] == arm and checkpoint["epochs"] == 40
            assert checkpoint["updates"] == record["updates"] == 1000
            assert checkpoint["training_ids"] == train and checkpoint["calibration_ids"] == calibration and checkpoint["screen_ids"] == screen
            assert checkpoint["geometry_preprocessing"] == preprocessing
            assert checkpoint["initial_sha256"] == record["initial_sha256"] == initial_sha
            assert checkpoint["orders_sha256"] == record["orders_sha256"] == sha(order_path)
            assert record["training_ids_sha256"] == ids_sha256(train)
            assert record["calibration_ids_sha256"] == ids_sha256(calibration)
            assert record["screen_ids_sha256"] == ids_sha256(screen)
            assert record["cpu_replay_max_abs"] == 0.0 and len(record["loss_history"]) == 40
            model = ProfileSupConHead(width=256)
            model.load_state_dict(checkpoint["model"], strict=True)
            replay = predict(model, visual, geometry, eval_index)
            assert replay.shape == (1521, 11) and replay.dtype == np.float32
            assert np.array_equal(replay, raw[key + "_raw"])
            replay_records.append({"seed": seed, "arm": arm, "checkpoint_sha256": sha(checkpoint_path),
                                   "all1521_raw_exact": True, "actual_updates": 1000})

    # Calibration labels are opened only after every raw/checkpoint replay is exact.
    y_calibration = read_labels(ROOT / config["labels"], calibration)
    recipes = json.loads(recipe_path.read_text())
    recipe_map = {(row["seed"], row["arm"]): row["recipe"] for row in recipes}
    assert set(recipe_map) == {(seed, arm) for seed in (42, 43) for arm in ARMS}
    with np.load(frozen_path, allow_pickle=False) as archive:
        frozen = {key: archive[key].copy() for key in archive.files}
    expected_frozen = {"item_id"} | {f"{arm}_seed{seed}_binary" for seed in (42, 43) for arm in ARMS}
    assert set(frozen) == expected_frozen and np.array_equal(frozen["item_id"], raw["item_id"])
    with np.load(output / "predictions.npz", allow_pickle=False) as archive:
        predictions = {key: archive[key].copy() for key in archive.files}
    assert set(predictions) == expected_raw | (expected_frozen - {"item_id"})
    assert all(np.array_equal(predictions[key], value) for key, value in raw.items())
    assert all(np.array_equal(predictions[key], value) for key, value in frozen.items() if key != "item_id")
    binary_by_key = {}
    for seed in (42, 43):
        for arm in ARMS:
            key = f"{arm}_seed{seed}"
            probability = raw[key + "_raw"]
            independently_fit = fit_block_calibration_v2(y_calibration, probability[:500], probability[:500, :10])
            assert independently_fit == recipe_map[(seed, arm)]
            binary = apply_block_calibration_v2(probability, probability[:, :10], independently_fit)
            assert binary.dtype == np.int8 and binary.shape == (1521, 11)
            assert frozen[key + "_binary"].dtype == np.int8
            assert np.array_equal(binary, frozen[key + "_binary"])
            binary_by_key[key] = binary

    # Frozen hashes are checked before screen labels are first opened.
    assert sha(raw_path) == frozen_manifest["raw_sha256"]
    assert sha(frozen_path) == frozen_manifest["binaries_sha256"]
    assert sha(recipe_path) == frozen_manifest["recipes_sha256"]
    y_screen = read_labels(ROOT / config["labels"], screen)
    audited_metrics = {}
    for seed in (42, 43):
        for arm in ARMS:
            key = f"{arm}_seed{seed}"
            probability, binary = raw[key + "_raw"][500:], binary_by_key[key][500:]
            score, f1, tp, fp, fn = manual_metrics(y_screen, binary)
            stored, recipe = primary["metrics"][key], recipe_map[(seed, arm)]
            assert all(abs(score[name] - stored["score"][name]) <= 1e-12 for name in score)
            assert np.allclose(f1, stored["f1"], rtol=0, atol=1e-15)
            assert np.array_equal(tp, stored["tp"]) and np.array_equal(fp, stored["fp"]) and np.array_equal(fn, stored["fn"])
            assert np.array_equal(average_precision_score(y_screen, probability, average=None), stored["raw_ap"])
            reconciled = enforce_quality_consistency(probability, recipe["quality"]["alpha"], recipe["quality"]["rule"])
            assert np.array_equal(average_precision_score(y_screen, reconciled, average=None), stored["reconciled_ap"])
            audited_metrics[key] = score

    comparisons = {}
    assert len(primary["comparisons"]) == 2
    for seed in (42, 43):
        supcon_key, base_key = f"supcon_profile_seed{seed}", f"bce_two_forward_seed{seed}"
        delta = audited_metrics[supcon_key]["score"] - audited_metrics[base_key]["score"]
        quality_delta = audited_metrics[supcon_key]["quality_f1"] - audited_metrics[base_key]["quality_f1"]
        defect_delta = audited_metrics[supcon_key]["artefacts_f1"] - audited_metrics[base_key]["artefacts_f1"]
        stored = next(row for row in primary["comparisons"] if row["seed"] - spec["producer_bootstrap_seed_base"] == seed)
        producer_bootstrap_seed = stored["seed"]
        assert stored["comparison"] == "supcon_profile-bce_two_forward"
        assert abs(delta - stored["score_delta"]) <= 1e-12
        assert abs(quality_delta - stored["quality_f1_delta"]) <= 1e-12
        assert abs(defect_delta - stored["weighted_defect_f1_delta"]) <= 1e-12
        assert stored["bootstrap_reps"] == 1000 and producer_bootstrap_seed == 20260910 + seed
        comparisons[str(seed)] = {"training_seed": seed, "producer_bootstrap_seed": producer_bootstrap_seed,
                                  "producer_seed_field_corrected": True,
                                  "score_delta": delta, "quality_contribution": 10 * quality_delta,
                                  "weighted_defect_contribution": 10 * defect_delta,
                                  "bootstrap": bootstrap(y_screen, binary_by_key[base_key][500:],
                                                         binary_by_key[supcon_key][500:], spec["bootstrap_replicates"],
                                                         spec["bootstrap_seed"] + seed)}

    assert sha(raw_path) == raw_manifest["raw_sha256"] and sha(records_path) == raw_manifest["records_sha256"]
    result = {"status": "passed", "fits": 4, "rows": 1521, "records": replay_records,
              "positive_weight_float32": positive_weight.tolist(), "train_quality_rule_exact": True,
              "metrics": audited_metrics, "comparisons": comparisons,
              "producer_comparison_schema_correction": "Producer comparison seed was overwritten by paired_ci bootstrap seed; training_seed = stored seed - 20260910.",
              "raw_stage_manifest_exact": True, "frozen_stage_manifest_exact": True,
              "combined_predictions_arrays_exact": True,
              "calibration_binary_dtype": "int8", "screen_targets_opened_after_frozen_hashes": True}
    (spec_path.parent / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
