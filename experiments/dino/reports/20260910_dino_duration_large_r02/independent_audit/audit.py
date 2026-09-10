"""Independent terminal audit for six-epoch last4 DINO duration-plus-schedule run."""
import argparse, gc, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from scripts.train_dino_duration_large_r02 import planned_orders, schedule_learning_rates, split_ids  # noqa: E402
from scripts.train_dino_dense_depth_screen import make_model  # noqa: E402
from scripts.evaluate_dino_dense_depth_extended import transform_geometry  # noqa: E402
from scripts.finetune_dinov2_v2 import cache_transform  # noqa: E402
from scripts.train_v2 import infer, loader, seed_everything  # noqa: E402
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2  # noqa: E402
from src.config import TARGET_COLUMNS  # noqa: E402
from src.data_v2 import MultiViewDatasetStrict  # noqa: E402
from src.nested_seven_contract import ids_sha256  # noqa: E402
from src.metrics import enforce_quality_consistency  # noqa: E402
from src.precision_contract import apply_precision_contract, training_precision_contract  # noqa: E402
from src.tabular_pipeline import assemble, cleaned_geometry  # noqa: E402


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manual(y, binary):
    y, binary = np.asarray(y, bool), np.asarray(binary, bool)
    tp, fp, fn = (y & binary).sum(0), ((~y) & binary).sum(0), (y & (~binary)).sum(0)
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(11, float), where=denominator > 0)
    support = y[:, :10].sum(0); defects = float(np.dot(f1[:10], support) / support.sum())
    return {"quality_f1": float(f1[-1]), "artefacts_f1": defects,
            "score": float(10 * f1[-1] + 10 * defects)}, f1, tp, fp, fn


def bootstrap(y, reference, candidate, replicates, seed):
    rng, total, quality, defects = np.random.default_rng(seed), [], [], []
    for _ in range(replicates):
        index = rng.integers(0, len(y), len(y))
        a, b = manual(y[index], reference[index])[0], manual(y[index], candidate[index])[0]
        quality.append(10 * (b["quality_f1"] - a["quality_f1"]))
        defects.append(10 * (b["artefacts_f1"] - a["artefacts_f1"]))
        total.append(b["score"] - a["score"])
    return {"n": replicates, "seed": seed, "score_mean": float(np.mean(total)),
            "score_ci95": np.quantile(total, [.025, .975]).tolist(),
            "quality_contribution_mean": float(np.mean(quality)),
            "quality_contribution_ci95": np.quantile(quality, [.025, .975]).tolist(),
            "weighted_defect_contribution_mean": float(np.mean(defects)),
            "weighted_defect_contribution_ci95": np.quantile(defects, [.025, .975]).tolist(),
            "conditional_fixed_predictions": True}


def same_preprocessing(left, right):
    for key in ("columns", "dropped", "kind", "fit_ids_sha256"):
        assert left[key] == right[key], key
    for key in ("median", "mean", "std"):
        assert np.array_equal(np.asarray(left[key]), np.asarray(right[key])), key


def independent_first_update_comparison(observed, reference, guard):
    assert guard == {"norm_rtol": 1e-5, "norm_atol": 1e-6}
    assert set(observed) == set(reference) == {
        "block_gradient_norms", "sampled_parameter", "parameter_max_update"}
    assert set(observed["block_gradient_norms"]) == set(reference["block_gradient_norms"]) == {
        "8", "9", "10", "11"}
    norms = {}
    for key in ("8", "9", "10", "11"):
        actual = float(observed["block_gradient_norms"][key])
        expected = float(reference["block_gradient_norms"][key])
        finite_positive = np.isfinite(actual) and np.isfinite(expected) and actual > 0 and expected > 0
        difference = abs(actual - expected) if finite_positive else None
        limit = guard["norm_atol"] + guard["norm_rtol"] * abs(expected) if finite_positive else None
        norms[key] = {"actual": actual if np.isfinite(actual) else None,
                      "reference": expected if np.isfinite(expected) else None,
                      "absolute_difference": difference, "limit": limit,
                      "pass": bool(finite_positive and difference <= limit)}
    exact_name = observed["sampled_parameter"] == reference["sampled_parameter"]
    update = observed["parameter_max_update"]
    exact_update = bool(np.isfinite(update) and update > 0 and update == reference["parameter_max_update"])
    return {"guard": guard, "norms": norms, "sampled_parameter_exact": bool(exact_name),
            "parameter_max_update_exact": exact_update,
            "pass": bool(exact_name and exact_update and all(item["pass"] for item in norms.values())),
            "scope": "Engineering guard on four initial scalar norms; not a bound on component gradients or later trajectory."}


def terminal_gate(output):
    required = ["raw_complete.json", "calibration_complete.json", "results.json", "fixed_contrasts.json"]
    if not all((output / name).is_file() for name in required):
        raise RuntimeError("duration r02 producer is not terminal")
    raw = json.loads((output / "raw_complete.json").read_text())
    calibration = json.loads((output / "calibration_complete.json").read_text())
    result = json.loads((output / "results.json").read_text())
    if raw.get("status") != "completed" or calibration.get("status") != "completed" or result.get("status") != "completed":
        raise RuntimeError("terminal status schema")
    if raw.get("held_labels_read") is not False or calibration.get("held_labels_read") is not False:
        raise RuntimeError("label-stage attestation")
    if len(raw.get("records", [])) != 2 or len(result.get("records", [])) != 2:
        raise RuntimeError("two final models required")
    progress = json.loads((output / "progress.json").read_text())
    if progress.get("status") != "completed" or Path("/proc", str(int(progress["pid"]))).exists():
        raise RuntimeError("recorded producer process still present")
    return result, raw, calibration


def main(spec_path):
    spec = json.loads(spec_path.read_text())
    config_path = ROOT / spec["run_config"]
    config = json.loads(config_path.read_text())
    output = ROOT / config["output"]
    primary, raw_manifest, calibration_manifest = terminal_gate(output)
    assert sha(config_path) == spec["run_config_sha256"]
    assert sha(ROOT / spec["runner"]) == spec["runner_sha256"]
    assert primary["config_sha256"] == sha(config_path)
    assert primary["source_hashes"] == config["input_sha256"]
    for path, digest in config["input_sha256"].items():
        target = Path(path) if Path(path).is_absolute() else ROOT / path
        assert sha(target) == digest, path
    assert config["epochs"] == config["recipe"]["epochs"] == 6
    assert config["first_update_guard"] == {"norm_rtol": 1e-5, "norm_atol": 1e-6}
    assert config["depths"] == [4] and config["seeds"] == [42, 43]
    assert config["expected_updates_per_arm"] == 4098
    assert config["backbone_lr"] == 1e-5 and config["head_lr"] == 5e-5 and config["weight_decay"] == .01
    assert config["workers"] == 2 and config["microbatch"] == 2 and config["accumulation"] == 4

    train, calibration, held = split_ids(config)
    assert [len(train), len(calibration), len(held)] == [5461, 500, 3003]
    source_config = json.loads((ROOT / config["source_config"]).read_text())
    source_results = json.loads((ROOT / config["source_results"]).read_text())
    assert source_config["manifest"] == config["manifest"] and source_config["folds"] == config["folds"]
    source_scaler = json.loads((ROOT / config["preprocessing_source"]).read_text())
    saved_scaler = json.loads((output / "preprocessing.json").read_text())
    same_preprocessing(saved_scaler, source_scaler)
    assert saved_scaler["fit_ids_sha256"] == ids_sha256(train)
    frame = cleaned_geometry(assemble(ROOT / "data/AIC_data", "train")[0])
    assert json.loads((output / "image_hashes.json").read_text()) == json.loads((ROOT / config["image_hashes_source"]).read_text())

    six_schedule = schedule_learning_rates(6)
    three_schedule = schedule_learning_rates(3)
    schedule_doc = json.loads((output / "planned_learning_rates.json").read_text())
    assert schedule_doc["six_epoch"] == six_schedule and schedule_doc["source_three_epoch"] == three_schedule
    assert schedule_doc["scope"] == "duration plus schedule, not identical first3 trajectory"
    assert six_schedule[:3] != three_schedule and six_schedule[0] == three_schedule[0]
    for seed in config["seeds"]:
        plan = planned_orders(train, seed, 6, 2)
        assert json.loads((output / f"planned_seed{seed}_orders.json").read_text()) == plan
        actual = json.loads((output / f"depth4_seed{seed}_orders.json").read_text())
        historical = json.loads((ROOT / config["source_report"] / f"depth4_seed{seed}_orders.json").read_text())
        assert actual == plan and actual[:3] == historical

    geometry_all = np.asarray(transform_geometry(frame, train + calibration + held, saved_scaler), dtype=np.float32)
    geometry = pd.DataFrame(geometry_all, columns=saved_scaler["columns"]); geometry.insert(0, "item_id", train + calibration + held)
    image_index = {item: ROOT / config["image_root"] / f"{item}.png" for item in train + calibration + held}
    dataset = MultiViewDatasetStrict(pd.DataFrame({"item_id": calibration + held}), image_index, geometry, 336, False, "none")
    dataset.transform = cache_transform(json.loads((ROOT / config["cache_config"]).read_text()))
    eval_loader = loader(dataset, 2, config["workers"])
    torch.set_num_threads(2); seed_everything(42); apply_precision_contract(training_precision_contract())

    binaries, probabilities, records = {}, {}, []
    source_records = source_results["records"]
    for seed in config["seeds"]:
        arm = f"depth4_seed{seed}"
        record = next(row for row in primary["records"] if row["arm"] == arm)
        raw_record = next(row for row in raw_manifest["records"] if row["arm"] == arm)
        assert raw_record == {key: value for key, value in record.items() if key not in ("calibration", "reload_binary_exact", "held")}
        warm_path = Path(config["source_models"]) / f"warm_{seed}.pt"
        warm = torch.load(warm_path, map_location="cpu", weights_only=False)
        assert sha(warm_path) == record["warm_sha256"]
        assert warm["train_ids"] == train and warm["seed"] == seed
        same_preprocessing(warm["preprocessing"], saved_scaler)
        assert warm["precision_contract"] == training_precision_contract()
        baseline = next(row for row in source_records if row["arm"] == arm)
        assert baseline["warm_sha256"] == record["warm_sha256"]
        saved_comparison = json.loads((output / f"{arm}_first_update_comparison.json").read_text())
        assert saved_comparison["observed"] == record["first_update"]
        assert saved_comparison["reference"] == baseline["first_update"]
        independent_comparison = independent_first_update_comparison(
            record["first_update"], baseline["first_update"], config["first_update_guard"])
        assert saved_comparison == {"observed": record["first_update"],
                                    "reference": baseline["first_update"], **independent_comparison}
        assert independent_comparison["pass"] is True
        checkpoint_path = Path(record["checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert sha(checkpoint_path) == record["checkpoint_sha256"]
        assert checkpoint["training_ids"] == train and checkpoint["seed"] == seed and checkpoint["depth"] == 4
        assert checkpoint["epochs"] == 6 and checkpoint["updates"] == record["updates"] == {"successful": 4098, "skipped": 0}
        same_preprocessing(checkpoint["preprocessing"], saved_scaler)
        assert checkpoint["warm_sha256"] == sha(warm_path)
        assert checkpoint["config_sha256"] == sha(config_path) and checkpoint["input_sha256"] == config["input_sha256"]
        assert checkpoint["precision_contract"] == primary["precision_contract"] == training_precision_contract()
        model = make_model(config, 4)
        missing, unexpected = model.load_state_dict(checkpoint["state"], strict=False)
        assert not unexpected and set(checkpoint["state"]) == {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        assert not (set(checkpoint["state"]) & set(missing))
        replay = infer(model, eval_loader, torch.device("cuda"))
        with np.load(output / f"{arm}_raw.npz", allow_pickle=False) as archive:
            ids = archive["item_id"].astype(str).tolist(); probability = archive["probability"].copy(); producer_replay = archive["replay_probability"].copy()
        assert ids == calibration + held and probability.shape == producer_replay.shape == replay.shape == (3503, 11)
        for values in (probability, producer_replay, replay):
            assert np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()
        assert sha(output / f"{arm}_raw.npz") == raw_manifest["raw_sha256"][arm]
        producer_error = float(np.max(np.abs(probability - producer_replay)))
        assert producer_error == record["reload_max_abs"]
        error = float(np.max(np.abs(probability - replay)))
        assert error <= spec["raw_replay_tolerance"] and record["reload_max_abs"] <= spec["raw_replay_tolerance"]
        recipe = json.loads((output / f"{arm}_calibration.json").read_text())
        assert recipe == record["calibration"] == calibration_manifest["recipes"][arm]
        with np.load(output / f"{arm}_predictions.npz", allow_pickle=False) as archive:
            assert archive["item_id"].astype(str).tolist() == ids
            assert np.array_equal(archive["probability"], probability)
            assert np.array_equal(archive["replay_probability"], producer_replay)
            saved_binary = archive["prediction"].copy()
        assert saved_binary.shape == (3503, 11) and saved_binary.dtype == np.int8
        assert np.isin(saved_binary, (0, 1)).all()
        independently_replayed_binary = apply_block_calibration_v2(replay, replay[:, :10], recipe)
        producer_replayed_binary = apply_block_calibration_v2(producer_replay, producer_replay[:, :10], recipe)
        assert independently_replayed_binary.dtype == producer_replayed_binary.dtype == np.int8
        assert np.isin(independently_replayed_binary, (0, 1)).all()
        assert np.array_equal(independently_replayed_binary, saved_binary)
        assert np.array_equal(producer_replayed_binary, saved_binary)
        assert sha(output / f"{arm}_predictions.npz") == calibration_manifest["prediction_sha256"][arm]
        assert sha(output / f"{arm}_calibration.json") == calibration_manifest["recipe_sha256"][arm]
        binaries[seed] = saved_binary; probabilities[seed] = probability
        records.append({"training_seed": seed, "checkpoint_sha256": sha(checkpoint_path),
                        "independent_gpu_replay_max_abs": error, "all3503_binary_exact": True,
                        "independent_first_update_comparison": independent_comparison})
        del model, checkpoint, replay; gc.collect(); torch.cuda.empty_cache()

    # Targets first open only after both independent raw replays and frozen SHA checks.
    labels = pd.read_csv(ROOT / config["labels"], dtype={"item_id": str}).set_index("item_id")
    y_cal_raw = labels.loc[calibration, TARGET_COLUMNS].to_numpy()
    y_held_raw = labels.loc[held, TARGET_COLUMNS].to_numpy()
    assert np.isin(y_cal_raw, (0, 1)).all() and np.isin(y_held_raw, (0, 1)).all()
    y_cal = y_cal_raw.astype(np.int8)
    y_held = y_held_raw.astype(np.int8)
    contrasts = json.loads((output / "fixed_contrasts.json").read_text())
    assert contrasts["single_model_primary"] is True and contrasts["no_selection"] is True
    comparisons = {}
    for seed in config["seeds"]:
        arm = f"depth4_seed{seed}"
        probability = probabilities[seed]
        recipe = fit_block_calibration_v2(y_cal, probability[:500], probability[:500, :10])
        assert recipe == calibration_manifest["recipes"][arm]
        binary = apply_block_calibration_v2(probability, probability[:, :10], recipe)
        assert np.array_equal(binary, binaries[seed])
        score, f1, *_ = manual(y_held, binary[500:])
        stored = next(row for row in primary["records"] if row["arm"] == arm)["held"]
        assert all(abs(score[key] - stored["score"][key]) <= 1e-12 for key in score)
        assert np.allclose(f1, stored["label_f1"], rtol=0, atol=1e-15)
        assert np.array_equal(average_precision_score(y_held, probability[500:], average=None), stored["raw_ap"])
        quality = recipe["quality"]
        reconciled = enforce_quality_consistency(probability[500:], quality["alpha"], quality["rule"])
        assert np.array_equal(average_precision_score(y_held, reconciled, average=None), stored["reconciled_ap"])
        with np.load(ROOT / config["source_report"] / f"{arm}_predictions.npz", allow_pickle=False) as archive:
            assert archive["item_id"].astype(str).tolist() == calibration + held
            source_probability = archive["probability"][500:].copy(); source_binary = archive["prediction"][500:].copy()
        source_score = manual(y_held, source_binary)[0]
        contrast = next(row for row in contrasts["records"] if row["training_seed"] == seed)
        assert all(abs(source_score[key] - contrast["source_three_epoch"][key]) <= 1e-12 for key in source_score)
        assert all(abs(score[key] - contrast["six_epoch"][key]) <= 1e-12 for key in score)
        assert abs((score["score"] - source_score["score"]) - contrast["score_delta"]) <= 1e-12
        comparisons[str(seed)] = {"training_seed": seed, "score_delta": score["score"] - source_score["score"],
                                  "bootstrap": bootstrap(y_held, source_binary, binary[500:], spec["bootstrap_replicates"], spec["bootstrap_seed"] + seed),
                                  "source_probability_loaded_for_ap_context_only": bool(np.isfinite(source_probability).all())}
    result = {"status": "passed", "records": records, "comparisons": comparisons,
              "saved_source_preprocessing_reused_without_refit": True,
              "scope": "Fresh six-epoch/cosine6 from saved warm versus saved three-epoch/cosine3; no optimizer resume and no isolated duration claim."}
    (spec_path.parent / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
