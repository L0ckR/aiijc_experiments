"""Independent CPU completion audit for the saved DINO warm-head control."""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_dino_dense_depth_extended import transform_geometry  # noqa: E402
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2  # noqa: E402
from src.config import TARGET_COLUMNS  # noqa: E402
from src.frozen_view_head_v2 import FrozenViewHeadV2  # noqa: E402
from src.metrics import enforce_quality_consistency  # noqa: E402
from src.nested_seven_contract import ids_sha256  # noqa: E402
from src.tabular_pipeline import assemble, cleaned_geometry  # noqa: E402

SEEDS = (42, 43)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manual(y, binary):
    y = np.asarray(y); binary = np.asarray(binary)
    assert y.shape == binary.shape and y.shape[1] == 11
    assert np.isin(y, (0, 1)).all() and binary.dtype == np.int8 and np.isin(binary, (0, 1)).all()
    yb, bb = y.astype(bool), binary.astype(bool)
    tp = (yb & bb).sum(0); fp = ((~yb) & bb).sum(0); fn = (yb & (~bb)).sum(0)
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(11), where=denom > 0)
    support = y[:, :10].sum(0)
    defects = float(np.dot(f1[:10], support) / support.sum())
    score = {"quality_f1": float(f1[10]), "artefacts_f1": defects,
             "score": float(10 * (f1[10] + defects))}
    return score, f1, tp, fp, fn


def bootstrap(y, reference, warm, replicates, seed):
    rng = np.random.default_rng(seed); total = []; quality = []; defects = []
    for _ in range(replicates):
        index = rng.integers(0, len(y), len(y))
        a = manual(y[index], reference[index])[0]; b = manual(y[index], warm[index])[0]
        total.append(b["score"] - a["score"])
        quality.append(b["quality_f1"] - a["quality_f1"])
        defects.append(b["artefacts_f1"] - a["artefacts_f1"])
    return {"replicates": replicates, "bootstrap_seed": seed,
            "score_mean": float(np.mean(total)), "score_ci95": np.quantile(total, [.025, .975]).tolist(),
            "quality_f1_mean": float(np.mean(quality)), "quality_f1_ci95": np.quantile(quality, [.025, .975]).tolist(),
            "artefacts_f1_mean": float(np.mean(defects)), "artefacts_f1_ci95": np.quantile(defects, [.025, .975]).tolist(),
            "conditional_fixed_predictions": True}


def same_preprocessing(left, right):
    keys = {"columns", "median", "mean", "std", "dropped", "kind", "fit_ids_sha256"}
    assert set(left) == set(right) == keys
    for key in ("columns", "dropped", "kind", "fit_ids_sha256"):
        assert left[key] == right[key], key
    for key in ("median", "mean", "std"):
        assert np.array_equal(np.asarray(left[key]), np.asarray(right[key])), key


def raw_cache(cache_path, cache_ids_path, ids):
    source_ids = pd.read_csv(cache_ids_path, dtype={"item_id": str}).item_id.astype(str).tolist()
    assert len(source_ids) == len(set(source_ids))
    positions = pd.Index(source_ids).get_indexer(ids); assert (positions >= 0).all()
    raw = np.load(cache_path, mmap_mode="r")[positions]
    values = np.asarray(raw, dtype=np.float32)
    assert values.shape == (len(ids), 6, 1536) and np.isfinite(values).all()
    return values


def predict(state, views, geometry):
    model = FrozenViewHeadV2(image_dim=1536, geometry_dim=766, targets=11, width=256)
    model.load_state_dict(state, strict=True); model.eval(); outputs = []
    with torch.inference_mode():
        for start in range(0, len(views), 64):
            outputs.append(torch.sigmoid(model(views[start:start + 64], geometry[start:start + 64])).numpy())
    probability = np.concatenate(outputs).astype(np.float32)
    assert probability.shape == (3503, 11) and np.isfinite(probability).all()
    assert ((0 <= probability) & (probability <= 1)).all()
    return probability


def terminal_gate(output):
    required = ["raw_two_warm_before_calibration_labels.npz", "raw_complete_before_calibration_labels.json",
                "recipes_binaries_before_held_labels.npz", "calibration_recipes.json",
                "frozen_before_held_labels.json", "predictions.npz", "results.json"]
    if not all((output / name).is_file() for name in required):
        raise RuntimeError("warm-control producer is not terminal")
    result = json.loads((output / "results.json").read_text())
    if result.get("status") != "completed": raise RuntimeError("terminal result status")
    return result


def main(spec_path):
    spec = json.loads(spec_path.read_text()); config_path = ROOT / spec["producer_config"]
    cfg = json.loads(config_path.read_text()); output = ROOT / cfg["output"]
    result = terminal_gate(output)
    assert sha(output / "results.json") == spec["producer_results_sha256"]
    assert sha(config_path) == spec["producer_config_sha256"]
    assert sha(ROOT / spec["producer_source"]) == spec["producer_source_sha256"]
    assert result["config_sha256"] == sha(config_path) and result["input_sha256"] == cfg["input_sha256"]
    for path, digest in cfg["input_sha256"].items():
        assert sha(ROOT / path if not Path(path).is_absolute() else path) == digest, path
    assert cfg["threads"] == 2 and cfg["interop_threads"] == 1 and cfg["batch_size"] == 64
    assert cfg["seeds"] == [42, 43]

    parts = json.loads((ROOT / cfg["manifest"]).read_text())["parts"]
    calibration = list(map(str, parts["calibration"]["ids"]))
    all_ids = pd.read_csv(ROOT / cfg["labels"], usecols=["item_id"], dtype=str).item_id.tolist()
    sources = {}; ids = None
    for seed in SEEDS:
        for name in ("last4", "all12"):
            path = ROOT / cfg["source_predictions"][str(seed)][name]
            with np.load(path, allow_pickle=False) as archive:
                current_ids = archive["item_id"].astype(str).tolist()
                probability = archive["probability"].copy(); binary = archive["prediction"].copy()
            assert len(current_ids) == 3503 and current_ids[:500] == calibration
            assert probability.shape == binary.shape == (3503, 11) and np.isfinite(probability).all()
            assert binary.dtype == np.int8 and np.isin(binary, (0, 1)).all()
            ids = current_ids if ids is None else ids
            assert current_ids == ids
            sources[(seed, name)] = (probability, binary)
    held = ids[500:]; train = [item for item in all_ids if item not in set(ids)]
    assert [len(train), len(calibration), len(held)] == [5461, 500, 3003]
    assert len(set(train + ids)) == 8964 and set(train + ids) == set(all_ids)

    raw_path = output / "raw_two_warm_before_calibration_labels.npz"
    raw_manifest = json.loads((output / "raw_complete_before_calibration_labels.json").read_text())
    frozen = json.loads((output / "frozen_before_held_labels.json").read_text())
    assert raw_manifest["rows"] == 3503 and raw_manifest["ordered_ids_sha256"] == ids_sha256(ids)
    assert raw_manifest["config_sha256"] == sha(config_path)
    assert raw_manifest["records"] == frozen["records"] == result["records"]
    assert sha(raw_path) == raw_manifest["raw_sha256"] == frozen["raw_sha256"] == result["raw_sha256"]
    binary_path = output / "recipes_binaries_before_held_labels.npz"; recipe_path = output / "calibration_recipes.json"
    assert sha(binary_path) == frozen["binaries_sha256"] == result["binaries_sha256"]
    assert sha(recipe_path) == frozen["recipes_sha256"]
    with np.load(raw_path, allow_pickle=False) as archive:
        assert archive.files == ["item_id", "warm_seed42_raw", "warm_seed43_raw"]
        assert archive["item_id"].astype(str).tolist() == ids
        saved_raw = {seed: archive[f"warm_seed{seed}_raw"].copy() for seed in SEEDS}
    with np.load(binary_path, allow_pickle=False) as archive:
        assert archive.files == ["item_id", "warm_seed42_binary", "warm_seed43_binary"]
        assert archive["item_id"].astype(str).tolist() == ids
        saved_binary = {seed: archive[f"warm_seed{seed}_binary"].copy() for seed in SEEDS}
    with np.load(output / "predictions.npz", allow_pickle=False) as archive:
        assert archive.files == ["item_id", "warm_seed42_raw", "warm_seed43_raw",
                                 "warm_seed42_binary", "warm_seed43_binary"]
        assert archive["item_id"].astype(str).tolist() == ids
        for seed in SEEDS:
            assert np.array_equal(archive[f"warm_seed{seed}_raw"], saved_raw[seed])
            assert np.array_equal(archive[f"warm_seed{seed}_binary"], saved_binary[seed])
    recipes_list = json.loads(recipe_path.read_text()); assert [row["seed"] for row in recipes_list] == [42, 43]
    recipes = {row["seed"]: row["recipe"] for row in recipes_list}

    views_np = raw_cache(ROOT / cfg["dino_cache"], ROOT / cfg["dino_ids"], ids)
    views = torch.from_numpy(views_np)
    source_scaler = json.loads((ROOT / cfg["source_preprocessing"]).read_text())
    frame = cleaned_geometry(assemble(ROOT / cfg["data_root"], "train")[0])
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    audit_records = []
    for seed in SEEDS:
        checkpoint_path = Path(cfg["warm_models"][str(seed)])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert set(checkpoint) == {"model", "preprocessing", "train_ids", "seed", "precision_contract"}
        assert checkpoint["seed"] == seed and checkpoint["train_ids"] == train
        assert checkpoint["precision_contract"] == cfg["expected_precision_contract"]
        same_preprocessing(checkpoint["preprocessing"], source_scaler)
        assert source_scaler["fit_ids_sha256"] == ids_sha256(train)
        geometry_np = transform_geometry(frame, ids, source_scaler); geometry = torch.from_numpy(geometry_np)
        replay = predict(checkpoint["model"], views, geometry)
        assert np.array_equal(replay, saved_raw[seed])
        binary = apply_block_calibration_v2(replay, replay[:, :10], recipes[seed])
        assert binary.dtype == np.int8 and np.array_equal(binary, saved_binary[seed])
        source_record = next(row for row in raw_manifest["records"] if row["seed"] == seed)
        assert source_record["checkpoint_sha256"] == sha(checkpoint_path)
        assert source_record["reload_max_abs"] == 0.0
        audit_records.append({"training_seed": seed, "all3503_raw_exact": True,
                              "all3503_binary_exact": True, "checkpoint_sha256": sha(checkpoint_path)})

    # Labels are opened only after both independent raw replays and frozen binary/recipe SHA checks.
    table = pd.read_csv(ROOT / cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    y_cal_raw = table.loc[calibration, TARGET_COLUMNS].to_numpy(); y_raw = table.loc[held, TARGET_COLUMNS].to_numpy()
    assert np.isin(y_cal_raw, (0, 1)).all() and np.isin(y_raw, (0, 1)).all()
    y_cal = y_cal_raw.astype(np.int8); y = y_raw.astype(np.int8)
    comparisons = []; independent_metrics = {}
    stored_comparisons = result["comparisons_saved_source"]
    for seed in SEEDS:
        recipe = fit_block_calibration_v2(y_cal, saved_raw[seed][:500], saved_raw[seed][:500, :10])
        assert recipe == recipes[seed]
        binary = apply_block_calibration_v2(saved_raw[seed], saved_raw[seed][:, :10], recipe)
        score, f1, tp, fp, fn = manual(y, binary[500:])
        reconciled = enforce_quality_consistency(saved_raw[seed][500:], recipe["quality"]["alpha"], recipe["quality"]["rule"])
        metrics = {"score": score, "f1": f1.tolist(), "tp": tp.astype(int).tolist(),
                   "fp": fp.astype(int).tolist(), "fn": fn.astype(int).tolist(),
                   "raw_ap": average_precision_score(y, saved_raw[seed][500:], average=None).tolist(),
                   "reconciled_ap": average_precision_score(y, reconciled, average=None).tolist()}
        stored = result["warm_metrics"][f"warm_seed{seed}"]
        for key in ("f1", "tp", "fp", "fn", "raw_ap", "reconciled_ap"):
            assert np.array_equal(metrics[key], stored[key]), (seed, key)
        assert all(abs(metrics["score"][key] - stored["score"][key]) <= 1e-12 for key in score)
        independent_metrics[str(seed)] = metrics
        for index, name in enumerate(("last4", "all12")):
            _, source_binary = sources[(seed, name)]; source_score = manual(y, source_binary[500:])[0]
            source_stored = next(row for row in stored_comparisons if row["seed"] == seed and row["comparison"] == f"warm_minus_{name}_saved_source_binary")
            assert all(abs(source_score[key] - source_stored["saved_source_score"][key]) <= 1e-12 for key in source_score)
            assert abs((score["score"] - source_score["score"]) - source_stored["score_delta"]) <= 1e-12
            assert abs((score["quality_f1"] - source_score["quality_f1"]) - source_stored["quality_f1_delta"]) <= 1e-12
            assert abs((score["artefacts_f1"] - source_score["artefacts_f1"]) - source_stored["artefacts_f1_delta"]) <= 1e-12
            comparisons.append({"training_seed": seed, "comparison": f"warm_minus_{name}",
                                "score_delta": score["score"] - source_score["score"],
                                "paired_bootstrap": bootstrap(y, source_binary[500:], binary[500:],
                                                              spec["bootstrap_replicates"],
                                                              spec["bootstrap_seed"] + seed * 10 + index)})
    payload = {"status": "passed", "records": audit_records, "metrics": independent_metrics,
               "comparisons": comparisons, "cache_transform": "raw float16 cache cast to float32; no normalization",
               "limitations": "Warm cached-head versus image fine-tuning is not an isolated update effect; held rows have development history."}
    (spec_path.parent / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
