"""Post-completion independent CPU replay for the matched component-context heads."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from src.block_calibration_v2 import apply_block_calibration_v2, validate_recipe
from src.component_context_head import ComponentContextHead
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency
from src.tabular_pipeline import assemble, cleaned_geometry
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from scripts.nested_seven_gpu_producer_v2 import ids_hash


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relations(z) -> np.ndarray:
    valid = z["slot_valid"].astype(bool)
    visual = z["visual_valid"].astype(bool)
    value = np.concatenate([z["slot_centroid"], z["slot_size"], z["slot_area_fraction"][:, None],
                            z["occupancy"], valid[:, None], visual[:, None]], axis=-1).astype(np.float32)
    assert value.shape == (9, 15) and np.isfinite(value).all() and not (visual & ~valid).any()
    value[~valid] = 0
    return value


def load_descriptors(head, ids, geometry, complete):
    encoder = json.loads((ROOT / head["encoder_config"]).read_text())
    item_root = Path(encoder["output"]) / "items"
    records = complete["records"]
    assert [x["item_id"] for x in records] == ids
    expected = {x["item_id"]: x["artifact_sha256"] for x in records}
    values = {k: [] for k in ("organizer", "control", "candidate", "relation", "slot_valid", "visual_valid")}
    for item in ids:
        path = item_root / f"{item}.npz"
        assert sha(path) == expected[item]
        with np.load(path, allow_pickle=False) as z:
            assert z["item_id"].item() == item
            values["organizer"].append(z["organizer_features"].copy())
            values["control"].append(z["control_tokens"].copy())
            values["candidate"].append(z["candidate_tokens"].copy())
            values["slot_valid"].append(z["slot_valid"].astype(bool))
            values["visual_valid"].append(z["visual_valid"].astype(bool))
            values["relation"].append(relations(z))
    tensors = {k: torch.from_numpy(np.stack(v).astype(bool if k.endswith("valid") else np.float32))
               for k, v in values.items()}
    tensors["geometry"] = torch.from_numpy(geometry)
    assert all(torch.isfinite(x).all() for x in tensors.values())
    return tensors


@torch.inference_mode()
def infer(model, tensors, arm):
    model.eval()
    chunks = []
    for ix in torch.arange(len(tensors["geometry"])).split(64):
        chunks.append(torch.sigmoid(model(tensors["organizer"][ix], tensors[arm][ix],
                                          tensors["geometry"][ix], tensors["relation"][ix],
                                          tensors["slot_valid"][ix], tensors["visual_valid"][ix])).numpy())
    return np.concatenate(chunks)


def metrics(y, p, b, recipe):
    q = recipe["quality"]
    reconciled = enforce_quality_consistency(p.astype(np.float64), q["alpha"], q["rule"])
    return {"score": competition_score(y, b),
            "raw_ap": average_precision_score(y, p, average=None).tolist(),
            "reconciled_ap": average_precision_score(y, reconciled, average=None).tolist(),
            "label_f1": f1_score(y, b, average=None, zero_division=0).tolist()}


def fast_score(y, b):
    tp = ((y == 1) & (b == 1)).sum(0).astype(float)
    fp = ((y == 0) & (b == 1)).sum(0).astype(float)
    fn = ((y == 1) & (b == 0)).sum(0).astype(float)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(11), where=(2 * tp + fp + fn) != 0)
    support = y[:, :10].sum(0).astype(float)
    defect = float(np.dot(f1[:10], support) / support.sum())
    return 10.0 * (defect + f1[-1])


def bootstrap(y, control, candidate, n, seed):
    rng = np.random.default_rng(seed)
    delta = np.empty(n)
    for i in range(n):
        ix = rng.integers(0, len(y), len(y))
        delta[i] = fast_score(y[ix], candidate[ix]) - fast_score(y[ix], control[ix])
    return {"replicates": n, "seed": seed, "delta_mean": float(delta.mean()),
            "ci95": np.quantile(delta, [.025, .975]).tolist(),
            "conditional_on_fixed_predictions": True}


def run(audit_config):
    spec = json.loads(audit_config.read_text())
    head_path = ROOT / spec["head_config"]
    source_path = ROOT / spec["head_source"]
    assert sha(head_path) == spec["head_config_sha256"]
    assert sha(source_path) == spec["head_source_sha256"]
    head = json.loads(head_path.read_text())
    for path, expected in head["input_sha256"].items():
        assert sha(Path(path) if Path(path).is_absolute() else ROOT / path) == expected, path
    manifest = json.loads((ROOT / head["manifest"]).read_text())["parts"]
    train, cal, screen = [manifest[x]["ids"] for x in ("train", "calibration", "screen")]
    ids = train + cal + screen
    assert [len(train), len(cal), len(screen)] == [1553, 500, 1021] and len(set(ids)) == 3074
    complete_path = Path(json.loads((ROOT / head["encoder_config"]).read_text())["output"]) / "complete.json"
    complete = json.loads(complete_path.read_text())
    assert complete["status"] == "completed" and complete["rows"] == 3074
    assert complete["labels_read"] is False and complete["fit_performed"] is False
    assert complete["source_sha256"] == sha(ROOT / head["encoder_runner"])
    scaler = json.loads((ROOT / head["preprocessing"]).read_text())
    assert scaler["fit_ids_sha256"] == ids_hash(train)
    frame = cleaned_geometry(assemble(ROOT / "data/AIC_data", "train")[0])
    geometry = transform_geometry(frame, ids, scaler)
    tensors = load_descriptors(head, ids, geometry, complete)
    output = ROOT / head["output"] / "full"
    model_root = ROOT / head["models"] / "full"
    primary = json.loads((output / "results.json").read_text())
    assert primary["status"] == "completed" and primary["mode"] == "full" and len(primary["records"]) == 4
    labels = pd.read_csv(ROOT / head["labels"], dtype={"item_id": str}).set_index("item_id")
    assert labels.index.is_unique
    y = labels.loc[screen, TARGET_COLUMNS].to_numpy(dtype=np.int8)
    saved = {}
    records = []
    initial_by_seed = {}
    order_hashes = {}
    for seed in head["seeds"]:
        arm_orders = []
        for arm in ("control", "candidate"):
            checkpoint_path = model_root / f"{arm}_{seed}.pt"
            ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            assert ck["seed"] == seed and ck["arm"] == arm and ck["fit_ids"] == train
            assert ck["preprocessing"] == scaler and ck["config_sha256"] == sha(head_path)
            assert ck["updates"] == 40 * ((1553 + 63) // 64)
            initial_by_seed.setdefault(str(seed), ck["initial_sha256"])
            assert initial_by_seed[str(seed)] == ck["initial_sha256"]
            orders_path = output / f"{arm}_{seed}_orders.json"
            orders = json.loads(orders_path.read_text())
            assert len(orders) == 40 and all(sorted(x) == list(range(1553)) for x in orders)
            arm_orders.append(orders)
            order_hashes[f"{arm}_{seed}"] = sha(orders_path)
            model = ComponentContextHead()
            model.load_state_dict(ck["model"], strict=True)
            p = infer(model, tensors, arm)[1553:]
            with np.load(output / f"{arm}_{seed}_predictions.npz", allow_pickle=False) as z:
                saved_ids = z["item_id"].astype(str)
                saved_p = z["probability"]
                saved_b = z["prediction"].astype(np.int8)
            assert np.array_equal(saved_ids, np.asarray(cal + screen))
            assert np.array_equal(p, saved_p)
            recipe = validate_recipe(json.loads((output / f"{arm}_{seed}_calibration.json").read_text()))
            b = apply_block_calibration_v2(p, p[:, :10], recipe)
            assert np.array_equal(b, saved_b)
            measured = metrics(y, p[500:], b[500:], recipe)
            original = next(x for x in primary["records"] if x["seed"] == seed and x["arm"] == arm)
            assert json.dumps(measured, sort_keys=True) == json.dumps(original["screen"], sort_keys=True)
            saved[(seed, arm)] = b[500:]
            records.append({"seed": seed, "arm": arm, "checkpoint_sha256": sha(checkpoint_path),
                            "probability_replay_max_abs": float(np.abs(p - saved_p).max()),
                            "binary_exact": True, "metrics": measured})
        assert arm_orders[0] == arm_orders[1]
    boot = {str(seed): bootstrap(y, saved[(seed, "control")], saved[(seed, "candidate")],
                                 spec["bootstrap_replicates"], spec["bootstrap_seed"] + seed)
            for seed in head["seeds"]}
    result = {"status": "passed", "head_source_sha256": sha(source_path),
              "head_config_sha256": sha(head_path), "primary_results_sha256": sha(output / "results.json"),
              "encoder_complete_sha256": sha(complete_path), "rows_replayed": 1521,
              "train_ids": 1553, "calibration_ids": 500, "screen_ids": 1021,
              "train_scaler_lineage_exact": True, "same_initialization_per_seed": initial_by_seed,
              "matched_orders_exact": True, "order_file_sha256": order_hashes,
              "records": records, "paired_bootstrap": boot,
              "limitations": "Conditional paired bootstrap over the reused screen with fixed predictions; no refit, HPO, independent validation, or causal claim."}
    (audit_config.parent / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(Path(args.config))
