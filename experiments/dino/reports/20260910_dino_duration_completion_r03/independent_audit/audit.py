"""Independent terminal audit for the bounded DINO r03 completion run."""
import argparse, gc, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from scripts.train_dino_duration_completion_r03 import planned_orders, schedule_learning_rates, split_ids  # noqa: E402
from scripts.train_dino_dense_depth_screen import make_model  # noqa: E402
from scripts.evaluate_dino_dense_depth_extended import transform_geometry  # noqa: E402
from scripts.finetune_dinov2_v2 import cache_transform  # noqa: E402
from scripts.train_v2 import infer, loader, seed_everything  # noqa: E402
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2  # noqa: E402
from src.config import TARGET_COLUMNS  # noqa: E402
from src.data_v2 import MultiViewDatasetStrict  # noqa: E402
from src.metrics import enforce_quality_consistency  # noqa: E402
from src.nested_seven_contract import ids_sha256  # noqa: E402
from src.precision_contract import apply_precision_contract, training_precision_contract  # noqa: E402
from src.tabular_pipeline import assemble, cleaned_geometry  # noqa: E402


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manual(y, binary):
    y, binary = np.asarray(y, bool), np.asarray(binary, bool)
    tp, fp, fn = (y & binary).sum(0), ((~y) & binary).sum(0), (y & (~binary)).sum(0)
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(11), where=denominator > 0)
    support = y[:, :10].sum(0)
    defects = float(np.dot(f1[:10], support) / support.sum())
    score = {"quality_f1": float(f1[-1]), "artefacts_f1": defects,
             "score": float(10 * f1[-1] + 10 * defects)}
    return score, f1, tp, fp, fn


def bootstrap(y, reference, candidate, replicates, seed):
    rng, total, quality, defects = np.random.default_rng(seed), [], [], []
    for _ in range(replicates):
        index = rng.integers(0, len(y), len(y))
        old = manual(y[index], reference[index])[0]
        new = manual(y[index], candidate[index])[0]
        quality.append(10 * (new["quality_f1"] - old["quality_f1"]))
        defects.append(10 * (new["artefacts_f1"] - old["artefacts_f1"]))
        total.append(new["score"] - old["score"])
    interval = lambda values: np.quantile(values, [.025, .975]).tolist()
    return {"n": replicates, "seed": seed, "score_mean": float(np.mean(total)),
            "score_ci95": interval(total),
            "quality_contribution_mean": float(np.mean(quality)),
            "quality_contribution_ci95": interval(quality),
            "weighted_defect_contribution_mean": float(np.mean(defects)),
            "weighted_defect_contribution_ci95": interval(defects),
            "conditional_fixed_predictions": True}


def same_preprocessing(left, right):
    for key in ("columns", "dropped", "kind", "fit_ids_sha256"):
        assert left[key] == right[key], key
    for key in ("median", "mean", "std"):
        assert np.array_equal(np.asarray(left[key]), np.asarray(right[key])), key


def require_binary_tensor(values, shape):
    assert values.shape == shape
    assert values.dtype == np.int8
    assert np.isin(values, (0, 1)).all()


def first_update_audit(observed, reference, guard):
    assert guard == {"norm_rtol": 1e-5, "norm_atol": 1e-6}
    assert set(observed) == set(reference) == {
        "block_gradient_norms", "sampled_parameter", "parameter_max_update"}
    norms = {}
    for key in ("8", "9", "10", "11"):
        actual, expected = float(observed["block_gradient_norms"][key]), float(reference["block_gradient_norms"][key])
        finite_positive = bool(np.isfinite(actual) and actual > 0 and np.isfinite(expected) and expected > 0)
        difference = abs(actual - expected) if finite_positive else None
        limit = guard["norm_atol"] + guard["norm_rtol"] * abs(expected) if finite_positive else None
        norms[key] = {"actual": actual if np.isfinite(actual) else None,
                      "reference": expected if np.isfinite(expected) else None,
                      "absolute_difference": difference, "historical_limit": limit,
                      "within_historical_tolerance": bool(finite_positive and difference <= limit),
                      "finite_positive_gate": finite_positive}
    name_exact = observed["sampled_parameter"] == reference["sampled_parameter"]
    update = float(observed["parameter_max_update"])
    update_exact = bool(np.isfinite(update) and update > 0 and update == reference["parameter_max_update"])
    return {"historical_guard": guard, "norms": norms,
            "sampled_parameter_exact": bool(name_exact), "parameter_max_update_exact": update_exact,
            "completion_gate_pass": bool(name_exact and update_exact and all(v["finite_positive_gate"] for v in norms.values())),
            "historical_all_norms_within_tolerance": all(v["within_historical_tolerance"] for v in norms.values()),
            "scope": "Norm tolerances are descriptive under r03; no full-trajectory equality claim."}


def terminal_gate(output, spec):
    if spec.get("primary_results_sha256") is None:
        raise RuntimeError("primary_results_sha256 is null; root must pin terminal primary results before execution")
    required = ["raw_complete.json", "calibration_complete.json", "results.json", "fixed_contrasts.json"]
    if not all((output / name).is_file() for name in required):
        raise RuntimeError("duration completion r03 producer is not terminal")
    assert sha(ROOT / spec["primary_results"]) == spec["primary_results_sha256"]
    raw, calibration = (json.loads((output / name).read_text()) for name in ("raw_complete.json", "calibration_complete.json"))
    result = json.loads((output / "results.json").read_text())
    if any(x.get("status") != "completed" for x in (raw, calibration, result)):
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
    primary, raw_manifest, calibration_manifest = terminal_gate(output, spec)
    assert sha(config_path) == spec["run_config_sha256"]
    assert sha(ROOT / spec["runner"]) == spec["runner_sha256"]
    assert primary["config_sha256"] == sha(config_path)
    assert primary["source_hashes"] == config["input_sha256"]
    for path, digest in config["input_sha256"].items():
        target = Path(path) if Path(path).is_absolute() else ROOT / path
        assert sha(target) == digest, path
    assert config["epochs"] == config["recipe"]["epochs"] == 6
    assert config["depths"] == [4] and config["seeds"] == [42, 43]
    assert config["expected_updates_per_arm"] == 4098
    assert (config["backbone_lr"], config["head_lr"], config["weight_decay"]) == (1e-5, 5e-5, .01)
    assert (config["workers"], config["microbatch"], config["accumulation"]) == (2, 2, 4)
    assert config["completion_contract"] == "preserve_seed42_train_seed43_nondeterministic_math_with_norm_diagnostic"

    train, calibration, held = split_ids(config)
    assert [len(train), len(calibration), len(held)] == [5461, 500, 3003]
    source_config = json.loads((ROOT / config["source_config"]).read_text())
    source_results = json.loads((ROOT / config["source_results"]).read_text())
    reuse_config = json.loads((ROOT / "experiments/dino/reports/20260910_dino_duration_large_r02/config.json").read_text())
    assert sha(ROOT / "experiments/dino/reports/20260910_dino_duration_large_r02/config.json") == config["reuse_config_sha256"]
    assert source_config["manifest"] == config["manifest"] and source_config["folds"] == config["folds"]
    source_scaler = json.loads((ROOT / config["preprocessing_source"]).read_text())
    saved_scaler = json.loads((output / "preprocessing.json").read_text())
    same_preprocessing(saved_scaler, source_scaler)
    assert saved_scaler["fit_ids_sha256"] == ids_sha256(train)
    frame = cleaned_geometry(assemble(ROOT / "data/AIC_data", "train")[0])
    saved_image_hashes = json.loads((output / "image_hashes.json").read_text())
    source_image_hashes = json.loads((ROOT / config["image_hashes_source"]).read_text())
    assert saved_image_hashes == source_image_hashes
    assert json.loads((output / "planned_learning_rates.json").read_text()) == {
        "six_epoch": schedule_learning_rates(6), "source_three_epoch": schedule_learning_rates(3),
        "scope": "duration plus schedule, not identical first3 trajectory"}
    for seed in config["seeds"]:
        plan = planned_orders(train, seed, 6, 2)
        assert json.loads((output / f"planned_seed{seed}_orders.json").read_text()) == plan
        actual = json.loads((output / f"depth4_seed{seed}_orders.json").read_text())
        historical = json.loads((ROOT / config["source_report"] / f"depth4_seed{seed}_orders.json").read_text())
        assert actual == plan and actual[:3] == historical

    geometry_values = np.asarray(transform_geometry(frame, train + calibration + held, saved_scaler), dtype=np.float32)
    geometry = pd.DataFrame(geometry_values, columns=saved_scaler["columns"])
    geometry.insert(0, "item_id", train + calibration + held)
    image_index = {item: ROOT / config["image_root"] / f"{item}.png" for item in train + calibration + held}
    assert set(saved_image_hashes) == set(image_index)
    assert {item: sha(path) for item, path in image_index.items()} == saved_image_hashes
    dataset = MultiViewDatasetStrict(pd.DataFrame({"item_id": calibration + held}), image_index, geometry, 336, False, "none")
    dataset.transform = cache_transform(json.loads((ROOT / config["cache_config"]).read_text()))
    eval_loader = loader(dataset, 2, config["workers"])
    torch.set_num_threads(2); seed_everything(42); apply_precision_contract(training_precision_contract())

    binaries, probabilities, records = {}, {}, []
    for seed in config["seeds"]:
        arm = f"depth4_seed{seed}"
        record = next(row for row in primary["records"] if row["arm"] == arm)
        baseline = next(row for row in source_results["records"] if row["arm"] == arm)
        raw_record = next(row for row in raw_manifest["records"] if row["arm"] == arm)
        assert raw_record == {k: v for k, v in record.items() if k not in ("calibration", "reload_binary_exact", "held")}
        expected_origin = "preserved_r02" if seed == 42 else "new_seed43_r03"
        expected_fit_config = config["reuse_config_sha256"] if seed == 42 else sha(config_path)
        assert record["fit_origin"] == expected_origin and record["fit_config_sha256"] == expected_fit_config
        if seed == 42:
            reused_record = next(row for row in json.loads((ROOT / config["reuse_partial_results"]).read_text()) if row["arm"] == arm)
            assert record["checkpoint"] == config["reuse_checkpoint"] == reused_record["checkpoint"]
            assert record["checkpoint_sha256"] == reused_record["checkpoint_sha256"] == sha(config["reuse_checkpoint"])
        warm_path = Path(config["source_models"]) / f"warm_{seed}.pt"
        warm = torch.load(warm_path, map_location="cpu", weights_only=False)
        assert sha(warm_path) == record["warm_sha256"] == baseline["warm_sha256"]
        assert warm["train_ids"] == train and warm["seed"] == seed
        same_preprocessing(warm["preprocessing"], saved_scaler)
        assert warm["precision_contract"] == training_precision_contract()
        first_update = first_update_audit(record["first_update"], baseline["first_update"], config["first_update_guard"])
        assert first_update["completion_gate_pass"] is True
        if seed == 43:
            saved = json.loads((output / f"{arm}_first_update_comparison.json").read_text())
            assert saved["observed"] == record["first_update"] and saved["reference"] == baseline["first_update"]
            assert saved["completion_gate_pass"] is True and saved["historical_norm_gate_is_diagnostic"] is True
        checkpoint_path = Path(record["checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert sha(checkpoint_path) == record["checkpoint_sha256"]
        assert checkpoint["training_ids"] == train and checkpoint["seed"] == seed and checkpoint["depth"] == 4
        assert checkpoint["epochs"] == 6 and checkpoint["updates"] == record["updates"] == {"successful": 4098, "skipped": 0}
        same_preprocessing(checkpoint["preprocessing"], saved_scaler)
        assert checkpoint["warm_sha256"] == sha(warm_path) and checkpoint["config_sha256"] == expected_fit_config
        assert checkpoint["precision_contract"] == primary["precision_contract"] == training_precision_contract()
        if seed == 42:
            assert checkpoint["input_sha256"] == reuse_config["input_sha256"]
        else:
            assert checkpoint["input_sha256"] == config["input_sha256"]
        model = make_model(config, 4)
        missing, unexpected = model.load_state_dict(checkpoint["state"], strict=False)
        assert not unexpected and not (set(checkpoint["state"]) & set(missing))
        assert set(checkpoint["state"]) == {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        replay = infer(model, eval_loader, torch.device("cuda"))
        with np.load(output / f"{arm}_raw.npz", allow_pickle=False) as archive:
            ids = archive["item_id"].astype(str).tolist()
            probability, producer_replay = archive["probability"].copy(), archive["replay_probability"].copy()
        assert ids == calibration + held and probability.shape == producer_replay.shape == replay.shape == (3503, 11)
        assert all(np.isfinite(x).all() and ((0 <= x) & (x <= 1)).all() for x in (probability, producer_replay, replay))
        assert sha(output / f"{arm}_raw.npz") == raw_manifest["raw_sha256"][arm]
        producer_error = float(np.max(np.abs(probability - producer_replay)))
        independent_error = float(np.max(np.abs(probability - replay)))
        assert producer_error == record["reload_max_abs"] <= spec["raw_replay_tolerance"]
        assert independent_error <= spec["raw_replay_tolerance"]
        recipe = json.loads((output / f"{arm}_calibration.json").read_text())
        assert recipe == record["calibration"] == calibration_manifest["recipes"][arm]
        with np.load(output / f"{arm}_predictions.npz", allow_pickle=False) as archive:
            assert archive["item_id"].astype(str).tolist() == ids
            assert np.array_equal(archive["probability"], probability)
            saved_binary = archive["prediction"].copy()
        require_binary_tensor(saved_binary, (3503, 11))
        assert np.array_equal(apply_block_calibration_v2(replay, replay[:, :10], recipe), saved_binary)
        assert sha(output / f"{arm}_predictions.npz") == calibration_manifest["prediction_sha256"][arm]
        assert sha(output / f"{arm}_calibration.json") == calibration_manifest["recipe_sha256"][arm]
        binaries[seed], probabilities[seed] = saved_binary, probability
        records.append({"training_seed": seed, "fit_origin": expected_origin,
                        "fit_config_sha256": expected_fit_config, "checkpoint_sha256": sha(checkpoint_path),
                        "producer_raw_replay_max_abs": producer_error,
                        "independent_gpu_replay_max_abs": independent_error,
                        "all3503_binary_exact": True, "first_update_audit": first_update})
        del model, checkpoint, replay; gc.collect(); torch.cuda.empty_cache()

    # Labels are first opened after both independent raw replays and frozen artifact checks.
    labels = pd.read_csv(ROOT / config["labels"], dtype={"item_id": str}).set_index("item_id")
    y_cal = labels.loc[calibration, TARGET_COLUMNS].to_numpy(dtype=np.int8)
    y_held = labels.loc[held, TARGET_COLUMNS].to_numpy(dtype=np.int8)
    assert np.isin(y_cal, (0, 1)).all() and np.isin(y_held, (0, 1)).all()
    contrasts = json.loads((output / "fixed_contrasts.json").read_text())
    assert contrasts["single_model_primary"] is True and contrasts["no_selection"] is True
    comparisons = {}
    for seed in config["seeds"]:
        arm, probability = f"depth4_seed{seed}", probabilities[seed]
        recipe = fit_block_calibration_v2(y_cal, probability[:500], probability[:500, :10])
        assert recipe == calibration_manifest["recipes"][arm]
        binary = apply_block_calibration_v2(probability, probability[:, :10], recipe)
        assert np.array_equal(binary, binaries[seed])
        score, f1, tp, fp, fn = manual(y_held, binary[500:])
        stored = next(row for row in primary["records"] if row["arm"] == arm)["held"]
        assert all(abs(score[key] - stored["score"][key]) <= 1e-12 for key in score)
        assert np.allclose(f1, stored["label_f1"], rtol=0, atol=1e-15)
        assert np.array_equal(average_precision_score(y_held, probability[500:], average=None), stored["raw_ap"])
        quality = recipe["quality"]
        reconciled = enforce_quality_consistency(probability[500:], quality["alpha"], quality["rule"])
        assert np.array_equal(average_precision_score(y_held, reconciled, average=None), stored["reconciled_ap"])
        with np.load(ROOT / config["source_report"] / f"{arm}_predictions.npz", allow_pickle=False) as archive:
            assert archive["item_id"].astype(str).tolist() == calibration + held
            source_probability, source_binary = archive["probability"][500:].copy(), archive["prediction"][500:].copy()
        require_binary_tensor(source_binary, (3003, 11))
        source_score, source_f1, *_ = manual(y_held, source_binary)
        source_stored = next(row for row in source_results["records"] if row["arm"] == arm)["held"]
        assert all(abs(source_score[key] - source_stored["score"][key]) <= 1e-12 for key in source_score)
        assert np.allclose(source_f1, source_stored["label_f1"], rtol=0, atol=1e-15)
        assert np.array_equal(average_precision_score(y_held, source_probability, average=None), source_stored["raw_ap"])
        contrast = next(row for row in contrasts["records"] if row["training_seed"] == seed)
        assert all(abs(source_score[key] - contrast["source_three_epoch"][key]) <= 1e-12 for key in source_score)
        assert all(abs(score[key] - contrast["six_epoch"][key]) <= 1e-12 for key in score)
        assert abs(score["score"] - source_score["score"] - contrast["score_delta"]) <= 1e-12
        comparisons[str(seed)] = {"training_seed": seed, "score_delta": score["score"] - source_score["score"],
                                  "six_epoch_manual": {"score": score, "label_f1": f1.tolist(),
                                                       "raw_ap": stored["raw_ap"], "reconciled_ap": stored["reconciled_ap"]},
                                  "source_three_epoch_manual": {"score": source_score, "label_f1": source_f1.tolist(),
                                                                "raw_ap": source_stored["raw_ap"]},
                                  "manual_counts": {"tp": tp.tolist(), "fp": fp.tolist(), "fn": fn.tolist()},
                                  "bootstrap": bootstrap(y_held, source_binary, binary[500:], spec["bootstrap_replicates"], spec["bootstrap_seed"] + seed),
                                  "source_three_epoch_metric_and_raw_ap_verified": True}
    result = {"status": "passed", "records": records, "comparisons": comparisons,
              "saved_source_preprocessing_reused_without_refit": True,
              "labels_opened_only_after_two_raw_replays": True,
              "scope": "Preserved r02 seed42 and new r03 seed43 six-epoch/cosine6 versus saved three-epoch/cosine3; norm tolerances descriptive; no full-trajectory equality or isolated-duration claim."}
    (spec_path.parent / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
