"""Independent CPU replay and metric audit of compensated KD good weights."""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import enforce_quality_consistency
from src.nested_seven_contract import ids_sha256, validate_plan

HELPER = Path("experiments/siglip/reports/20260910_nested_stack7_distill_r01/independent_audit/audit.py")
spec = importlib.util.spec_from_file_location("audited_kd_manual_helpers", HELPER)
helpers = importlib.util.module_from_spec(spec); spec.loader.exec_module(helpers)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def expected_weights(y, teacher):
    if y.shape != teacher.shape or y.shape[1] != 11 or not np.isin(y, [0, 1]).all():
        raise ValueError("invalid labels/teacher shape")
    if not np.isfinite(teacher).all() or (teacher < 0).any() or (teacher > 1).any():
        raise ValueError("invalid teacher")
    good = y[:, -1] == 1
    hard = good & (teacher[:, -1] < .5)
    g, h = int(good.sum()), int(hard.sum())
    if h <= 0 or 2*h >= g: raise ValueError("invalid compensation groups")
    w = np.ones(len(y), np.float32)
    w[hard] = 2
    w[good & ~hard] = (g - 2*h)/(g-h)
    return w


def check_metrics(y, raw, binary, recon, stored):
    scores, f1, tp, fp, fn = helpers.manual(y, binary)
    for key, value in scores.items():
        assert abs(value - stored["score"][key]) < 1e-12, key
    for name, value in (("tp", tp), ("fp", fp), ("fn", fn)):
        assert np.array_equal(value, stored[name]), name
    assert np.allclose(f1, stored["f1"], atol=1e-12, rtol=0)
    assert np.array_equal(average_precision_score(y, raw, average=None), stored["raw_ap"])
    assert np.array_equal(average_precision_score(y, recon, average=None), stored["reconciled_ap"])
    return scores


def main(path):
    started = time.monotonic(); a = json.loads(path.read_text())
    config_sha = sha(path)
    for p, digest in a["input_sha256"].items(): assert sha(p) == digest, p
    cp = Path(a["producer_config"]); c = json.loads(cp.read_text()); out = Path(c["output"])
    result = json.loads((out / "results.json").read_text())
    assert result["status"] == "completed" and result["fits"] == 6 and result["config_sha256"] == sha(cp)
    assert result["input_sha256"] == c["input_sha256"]
    for p, digest in c["input_sha256"].items(): assert sha(p) == digest, p
    assert not (path.parent / "results.json").exists()
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    plan = json.loads(Path(c["splits"]).read_text()); validate_plan(plan)
    labels = pd.read_csv(c["labels"], dtype={"item_id": str}).set_index("item_id")
    assert labels.index.is_unique and labels.index.tolist() == plan["item_ids"]
    assert np.isin(labels[TARGET_COLUMNS].to_numpy(), [0, 1]).all()
    canonical = labels.index.tolist(); loc = {s: i for i, s in enumerate(canonical)}
    cache_ids = pd.read_csv(c["siglip_ids"], dtype={"item_id": str}).item_id.tolist()
    positions = pd.Index(cache_ids).get_indexer(canonical); assert (positions >= 0).all()
    views = np.asarray(np.load(c["siglip_cache"], mmap_mode="r")[positions], np.float32)
    assert views.shape == (8964, 6, 2304) and np.isfinite(views).all()
    runs = json.loads((out / "training_runs_before_calibration.json").read_text())
    assert runs == result["training_runs"] and len(runs) == 6
    recipe_list = json.loads((out / "calibration_recipes.json").read_text())
    recipes = {(x["outer"], x["seed"]): x["recipe"] for x in recipe_list}; assert len(recipes) == 6
    raw_path = out / "raw_all_six_before_calibration_labels.npz"
    bin_path = out / "recipes_binaries_before_held_labels.npz"
    map_path = out / "hard_good_weight_maps_before_fit.npz"
    manifest = json.loads((out / "hard_good_weight_manifest.json").read_text())
    rs = json.loads((out / "raw_complete_before_calibration_labels.json").read_text())
    bs = json.loads((out / "recipes_complete_before_held_labels.json").read_text())
    assert manifest == result["hard_good_weight_maps"]
    assert sha(map_path) == manifest["maps_sha256"] == rs["maps_sha256"]
    assert rs["raw_sha256"] == bs["raw_sha256"] == result["raw_sha256"] == sha(raw_path)
    assert bs["binaries_sha256"] == result["frozen_sha256"] == sha(bin_path)
    assert bs["recipes_sha256"] == result["recipes_sha256"] == sha(out / "calibration_recipes.json")
    assert rs["runs_sha256"] == sha(out / "training_runs_before_calibration.json")
    assert rs["config_sha256"] == bs["config_sha256"] == manifest["config_sha256"] == sha(cp)
    replay = []; maximum = 0.
    with np.load(map_path) as maps, np.load(c["old_teacher"]) as teacher, np.load(raw_path) as raw, np.load(bin_path) as bins, np.load(out / "predictions.npz") as pred, np.load(c["old_predictions"]) as old:
        assert pred["pooled_item_id"].tolist() == old["pooled_item_id"].tolist() == canonical
        assert np.array_equal(pred["pooled_outer_fold"], old["pooled_outer_fold"])
        assert bins["item_id"].tolist() == canonical
        for outer in plan["outer_splits"]:
            no = outer["outer"]; dev, cal, held = [outer[k] for k in ("dev_ids", "cal_ids", "held_ids")]
            ydev = labels.loc[dev, TARGET_COLUMNS].to_numpy(np.int8)
            assert maps[f"o{no}_item_id"].tolist() == teacher[f"o{no}_item_id"].tolist() == dev
            expected = expected_weights(ydev, teacher[f"o{no}_teacher_target_t2"])
            assert np.array_equal(expected, maps[f"o{no}_quality_hard_weight"])
            assert np.array_equal(maps[f"o{no}_teacher_t2"], helpers.teacher_t2(teacher[f"o{no}_teacher_probability"]))
            g, scaler = helpers.geometry(c["data_root"], dev, cal+held)
            v = views[[loc[i] for i in cal+held]]; g = g[len(dev):]
            assert raw[f"o{no}_item_id"].tolist() == cal+held
            for seed in (42, 43):
                key = f"o{no}_hard_good_weighted_kd_seed{seed}"
                record = next(x for x in runs if x["outer"] == no and x["seed"] == seed)
                ck = torch.load(record["checkpoint"], map_location="cpu", weights_only=False)
                assert sha(record["checkpoint"]) == record["checkpoint_sha256"]
                assert (ck["outer"], ck["seed"], ck["arm"], ck["epochs"]) == (no, seed, "hard_good_weighted_kd", 40)
                assert ck["training_ids"] == dev and ck["calibration_ids"] == cal and ck["held_ids"] == held
                assert ck["updates"] == record["updates"] == 40*((len(dev)+63)//64)
                assert ck["config_sha256"] == sha(cp) and ck["teacher_inputs_sha256"] == sha(map_path)
                assert ck["hard_good_weight_map_sha256"] == hashlib.sha256(expected.tobytes()).hexdigest()
                assert record["training_ids_sha256"] == record["geometry_fit_ids_sha256"] == ids_sha256(dev)
                assert record["calibration_ids_sha256"] == ids_sha256(cal) and record["held_ids_sha256"] == ids_sha256(held)
                helpers.same_scaler(ck["geometry_preprocessing"], scaler)
                old_key = f"o{no}_seed{seed}"
                assert ck["initial_sha256"] == record["initial_sha256"] == sha(c["old_initial"][old_key])
                assert ck["orders_sha256"] == record["orders_sha256"] == sha(c["old_orders"][old_key])
                with np.load(c["old_orders"][old_key]) as orders:
                    assert all(np.array_equal(orders[f"epoch{i+1}"], order) for i, order in enumerate(helpers.orders(seed, len(dev))))
                p = helpers.predict(ck["model"], v, g)
                error = float(np.max(np.abs(p - raw[key+"_raw"]))); maximum = max(maximum, error)
                assert error == 0 and record["cpu_replay_max_abs"] == 0
                yc = labels.loc[cal, TARGET_COLUMNS].to_numpy(np.int8)
                recipe = fit_block_calibration_v2(yc, p[:len(cal)], p[:len(cal), :10])
                assert recipe == recipes[no, seed]
                binary = apply_block_calibration_v2(p, p[:, :10], recipe)
                assert np.array_equal(binary, bins[key+"_binary"]) and np.array_equal(p, pred[key+"_raw"])
                assert np.array_equal(binary, pred[key+"_binary"])
                held_idx = np.array([loc[i] for i in held])
                assert np.all(pred["pooled_outer_fold"][held_idx] == no)
                assert np.array_equal(pred[f"pooled_oof_hard_good_weighted_kd_seed{seed}_raw"][held_idx], p[len(cal):])
                assert np.array_equal(pred[f"pooled_oof_hard_good_weighted_kd_seed{seed}_binary"][held_idx], binary[len(cal):])
                q = recipe["quality"]; recon = enforce_quality_consistency(p[len(cal):], q["alpha"], q["rule"])
                yh = labels.loc[held, TARGET_COLUMNS].to_numpy(np.int8)
                check_metrics(yh, p[len(cal):], binary[len(cal):], recon, result["per_outer"][f"o{no}"][str(seed)]["hard_good_weighted_kd"])
                assert np.array_equal(pred[f"pooled_oof_hard_good_weighted_kd_seed{seed}_reconciled"][held_idx], recon)
                base_key = f"pooled_oof_stack7_kd_seed{seed}"
                check_metrics(yh, pred[base_key+"_raw"][held_idx], pred[base_key+"_binary"][held_idx],
                              pred[base_key+"_reconciled"][held_idx], result["per_outer"][f"o{no}"][str(seed)]["stack7_kd"])
                replay.append({"outer": no, "seed": seed, "raw_max_abs": error, "binary_exact": True})
        y = labels[TARGET_COLUMNS].to_numpy(np.int8); comparisons = []
        for seed in (42, 43):
            for suffix in ("raw", "binary", "reconciled"):
                key = f"pooled_oof_stack7_kd_seed{seed}_{suffix}"
                assert np.array_equal(pred[key], old[key])
            for arm in ("stack7_kd", "hard_good_weighted_kd"):
                key = f"pooled_oof_{arm}_seed{seed}"
                check_metrics(y, pred[key+"_raw"], pred[key+"_binary"], pred[key+"_reconciled"], result["pooled_outer_held"][str(seed)][arm])
            baseline = pred[f"pooled_oof_stack7_kd_seed{seed}_binary"]
            candidate = pred[f"pooled_oof_hard_good_weighted_kd_seed{seed}_binary"]
            delta = helpers.manual(y, candidate)[0]["score"] - helpers.manual(y, baseline)[0]["score"]
            reported = next(x for x in result["comparisons"] if x["seed"] == seed)
            assert abs(delta-reported["score_delta"]) < 1e-12
            ci = helpers.bootstrap(y, baseline, candidate, pred["pooled_outer_fold"], 2000, 20260910+seed)
            comparisons.append({"seed": seed, "score_delta": delta, "paired_bootstrap": ci})
    for p, digest in a["input_sha256"].items(): assert sha(p) == digest, p
    assert sha(path) == config_sha
    answer = {"status": "passed", "raw_replays": replay, "raw_max_abs": maximum, "all_six_binary_exact": True,
              "weight_maps_exact": 3, "comparisons": comparisons, "seconds": time.monotonic()-started,
              "config_sha256": config_sha, "input_sha256": a["input_sha256"],
              "limitations": ["Reused development; conditional fixed-prediction intervals only.",
                              "Teacher meta in-sample on own outer dev, not independently measured difficulty."]}
    (path.parent / "results.json").write_text(json.dumps(answer, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
