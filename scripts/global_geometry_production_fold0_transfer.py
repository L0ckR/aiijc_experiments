"""Fixed fold0 transfer of global-area geometry against byte-exact geom2 control."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from scripts.cached_blend_selection_fold0 import crossfit as legacy_crossfit
from scripts.evaluate_image_candidate import calibration_splits
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_csv(path, ids, *, round_trip=False):
    kwargs = {"dtype": {"item_id": str}}
    if round_trip: kwargs["float_precision"] = "round_trip"
    frame = pd.read_csv(path, **kwargs).set_index("item_id")
    if not frame.index.is_unique or not set(ids).issubset(frame.index):
        raise ValueError(f"duplicate or missing IDs: {path}")
    value = frame.loc[ids, ["p_" + c for c in TARGET_COLUMNS]].to_numpy(np.float64)
    if value.shape != (len(ids), 11) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
        raise ValueError(f"invalid probabilities: {path}")
    return value


def crossfit_v2(y, quality, defects, splits):
    binary = np.empty_like(y, dtype=np.int8); recipes = []
    for split, (fit, held) in enumerate(splits):
        recipe = fit_block_calibration_v2(y[fit], quality[fit], defects[fit])
        binary[held] = apply_block_calibration_v2(quality[held], defects[held], recipe)
        recipes.append({"split": split, "fit": fit.tolist(), "held": held.tolist(), "recipe": recipe})
    return binary, recipes


def fast_score(y, b):
    y = np.asarray(y, np.float64); b = np.asarray(b, np.float64)
    tp = (y*b).sum(0); fp = ((1-y)*b).sum(0); fn = (y*(1-b)).sum(0)
    f = 2*tp/np.maximum(2*tp+fp+fn, 1); support = y[:, :10].sum(0)
    return float(10*(f[-1] + (f[:10]*support).sum()/support.sum()))


def bootstrap(y, candidate, reference, draws, seed):
    rng = np.random.default_rng(seed); delta = np.empty(draws, np.float64)
    for i in range(draws):
        ix = rng.integers(0, len(y), len(y)); delta[i] = fast_score(y[ix], candidate[ix])-fast_score(y[ix], reference[ix])
    return np.quantile(delta, [.025, .975]).tolist()


def diagnostics(y, binary, quality, defects):
    total = y[:, :10].sum(); rows = []
    for j, name in enumerate(TARGET_COLUMNS):
        yy = y[:, j].astype(bool); bb = binary[:, j].astype(bool)
        tp = int(np.count_nonzero(yy & bb)); fp = int(np.count_nonzero(~yy & bb)); fn = int(np.count_nonzero(yy & ~bb))
        f1 = 0. if 2*tp+fp+fn == 0 else 2*tp/(2*tp+fp+fn)
        raw = quality[:, -1] if j == 10 else defects[:, j]
        rows.append({"label": name, "support": int(yy.sum()), "f1": f1,
                     "AP": float(average_precision_score(yy, raw)), "tp": tp, "fp": fp, "fn": fn,
                     "score_contribution": float(10*f1 if j == 10 else 10*f1*yy.sum()/total)})
    return rows


def validate_new_package(z, ids, fold_by_id, metadata):
    required = {"item_id", "fold", "global_geom2_oof_42", "global_geom2_oof_43", "control_geom2_oof_42", "control_geom2_oof_43"}
    if not required.issubset(z.files): raise ValueError("missing new OOF arrays")
    zid = z["item_id"].astype(str); folds = np.asarray(z["fold"])
    if len(zid) != 8964 or len(np.unique(zid)) != len(zid): raise ValueError("new OOF ID contract")
    if not np.array_equal(folds, np.asarray([fold_by_id[x] for x in zid])): raise ValueError("new OOF folds mismatch")
    pos = pd.Index(zid).get_indexer(ids)
    if (pos < 0).any() or not np.all(folds[pos] == 0): raise ValueError("fold0 overlap")
    for key in required - {"item_id", "fold"}:
        value = np.asarray(z[key]);
        if value.shape != (8964, 11) or not np.isfinite(value).all() or np.any((value < 0)|(value > 1)):
            raise ValueError(f"invalid {key}")
    runs = metadata.get("runs", [])
    for arm in ("global_geom2",):
        for seed in (42, 43):
            match = [r for r in runs if r.get("arm") == arm and r.get("seed") == seed and r.get("fold") == 0]
            if len(match) != 1 or match[0].get("training_rows") != 5961 or match[0].get("prediction_rows") != 3003:
                raise ValueError(f"missing fold0 producer metadata: {arm}/{seed}")
            run = match[0]; checkpoint = run.get("checkpoint"); expected_sha = run.get("checkpoint_sha256")
            if not checkpoint or not expected_sha or sha(checkpoint) != expected_sha:
                raise ValueError(f"checkpoint provenance mismatch: {arm}/{seed}")
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            required_state = {"training_ids", "held_fold", "training_folds", "arm", "seed"}
            if not isinstance(state, dict) or not required_state.issubset(state):
                raise ValueError(f"checkpoint contract incomplete: {arm}/{seed}")
            if state["arm"] != arm or state["seed"] != seed or state["held_fold"] != 0 or set(state["training_folds"]) != {1, 2}:
                raise ValueError(f"checkpoint identity/fold mismatch: {arm}/{seed}")
            training_ids = [str(x) for x in state["training_ids"]]
            expected_ids = {x for x, fold in fold_by_id.items() if fold in (1, 2)}
            if len(training_ids) != len(set(training_ids)) or set(training_ids) != expected_ids:
                raise ValueError(f"checkpoint training IDs overlap or incomplete: {arm}/{seed}")
    return pos


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True, type=Path); args = ap.parse_args()
    cfg = json.loads(args.config.read_text()); out = Path(cfg["output"])
    if (out/"results.json").exists(): raise FileExistsError("fresh result required")
    for path, expected in cfg["input_sha256"].items():
        if sha(path) != expected: raise ValueError(f"source hash mismatch: {path}")
    label_ids = pd.read_csv(cfg["labels"], usecols=["item_id"], dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")
    if not label_ids.index.is_unique or not folds.index.is_unique or set(label_ids.index) != set(folds.index): raise ValueError("label/fold IDs")
    ids = label_ids.index[folds.loc[label_ids.index, "fold"].to_numpy() == 0]
    if len(ids) != 3003: raise ValueError("fold0 row count")
    package = np.load(cfg["new_oof"]["path"], allow_pickle=False)
    metadata = json.loads(Path(cfg["new_oof"]["metadata"]).read_text())
    pos = validate_new_package(package, ids, folds["fold"].to_dict(), metadata)
    control = np.load(cfg["new_oof"]["control_reference"], allow_pickle=False)
    cp = pd.Index(control["item_id"].astype(str)).get_indexer(package["item_id"].astype(str))
    if (cp < 0).any(): raise ValueError("control reference ID overlap")
    for seed in (42, 43):
        if not np.array_equal(package[f"control_geom2_oof_{seed}"], control[f"geom2_oof_{seed}"][cp]):
            raise ValueError(f"control geom2 not byte-exact: {seed}")
    # Target columns remain unread until all new-producer/checkpoint gates pass.
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8); splits = calibration_splits(y)
    # Preserve the historical pandas parser for exact reproduction of the old CSV recipe.
    source = [load_csv(p, ids, round_trip=False) for p in cfg["production"]["validation_sources"]]
    qbase = .5*source[0] + .5*source[1]; dbase = .45*source[0][:, :10] + .45*source[1][:, :10] + .10*source[2][:, :10]
    legacy_base_raw = .5*source[0] + .5*source[1]
    legacy_stat_raw = .45*source[0] + .45*source[1] + .10*source[2]
    legacy_base, _ = legacy_crossfit(y, legacy_base_raw, splits)
    legacy_stat10, _ = legacy_crossfit(y, legacy_stat_raw, splits)
    ref = np.load(cfg["production"]["reference_binaries"], allow_pickle=False)
    rp = pd.Index(ref["item_id"].astype(str)).get_indexer(ids)
    if (rp < 0).any() or not np.array_equal(legacy_base, ref["baseline"][rp]): raise AssertionError("historical baseline replay")
    if not np.array_equal(legacy_stat10, ref["stat10"][rp]): raise AssertionError("historical coupled stat10 replay")
    best_stat10 = legacy_stat10.copy(); best_stat10[:, -1] = legacy_base[:, -1]
    scores = {"baseline":competition_score(y, legacy_base)["score"], "coupled_stat10":competition_score(y, legacy_stat10)["score"], "best_separate_stat10":competition_score(y, best_stat10)["score"]}
    for key, expected in cfg["production"]["expected_legacy_scores"].items():
        if abs(scores[key]-expected) > 1e-12: raise AssertionError(f"historical score: {key}")
    heads = {name: .5*np.asarray(package[f"{name}_oof_42"][pos], np.float64)+.5*np.asarray(package[f"{name}_oof_43"][pos], np.float64) for name in ("global_geom2", "control_geom2")}
    arms = {"baseline": (qbase, dbase)}
    for name, head in heads.items():
        arms[f"{name}_quality_10"] = (.9*qbase+.1*head, dbase)
        arms[f"{name}_defects_10"] = (qbase, .9*dbase+.1*head[:, :10])
    saved = {"item_id": ids.to_numpy(str), "y": y, "legacy_baseline":legacy_base, "legacy_coupled_stat10":legacy_stat10, "legacy_best_separate_stat10":best_stat10}; records = {}
    split_ids = {}
    for split, (fit, held) in enumerate(splits):
        split_ids[f"split{split}_fit"] = ids[fit].tolist(); split_ids[f"split{split}_held"] = ids[held].tolist()
    for name, (quality, defects) in arms.items():
        saved[f"{name}_raw_quality"] = quality; saved[f"{name}_raw_defects"] = defects
        b, recipes = crossfit_v2(y, quality, defects, splits); saved[name] = b
        records[name] = {"metrics": competition_score(y, b), "recipes": recipes, "per_label": diagnostics(y, b, quality, defects)}
    base = saved["baseline"]
    for name in records:
        records[name]["delta_vs_v2_baseline"] = fast_score(y, saved[name])-fast_score(y, base)
        records[name]["conditional_bootstrap1000_vs_v2_baseline"] = bootstrap(y, saved[name], base, cfg["evaluation"]["bootstrap_draws"], cfg["evaluation"]["bootstrap_seed"]+len(name))
        records[name]["changed_cells_by_label_vs_v2_baseline"] = np.count_nonzero(saved[name] != base, axis=0).tolist()
    for block in ("quality", "defects"):
        a, b = f"global_geom2_{block}_10", f"control_geom2_{block}_10"
        records[a]["primary_delta_vs_control_geom2"] = fast_score(y, saved[a])-fast_score(y, saved[b])
        records[a]["primary_bootstrap1000_vs_control_geom2"] = bootstrap(y, saved[a], saved[b], cfg["evaluation"]["bootstrap_draws"], cfg["evaluation"]["bootstrap_seed"]+(1 if block=="quality" else 2))
        records[a]["primary_changed_cells_by_label_vs_control_geom2"] = np.count_nonzero(saved[a] != saved[b], axis=0).tolist()
        untouched = slice(0, 10) if block == "quality" else -1
        if not np.array_equal(saved[a][:, untouched], base[:, untouched]) or not np.array_equal(saved[b][:, untouched], base[:, untouched]): raise AssertionError("untouched block changed")
    out.mkdir(parents=True, exist_ok=True); np.savez_compressed(out/"predictions.npz", **saved)
    (out/"split_ids.json").write_text(json.dumps(split_ids, indent=2)+"\n")
    result = {"status":"completed", "scope":"reused original fold0, not globally nested", "rows":len(ids),
              "legacy_source_replay":{"exact":True,"scores":scores,"best_definition":"first10 from coupled stat10; quality from baseline"}, "v2_baseline":records["baseline"]["metrics"],
              "records":records, "source_sha256":{"runner":sha(__file__),"config":sha(args.config),**{p:sha(p) for p in cfg["input_sha256"]}},
              "limitations":["Repeatedly used fold0 development evidence.","Only new global_geom2 producers prove fold0 exclusion here; control_geom2 is required byte-exact to the separately audited geometry-v2 OOF package.","Historical production producer lineage is unchanged.","Conditional bootstrap fixes fitted recipes and cannot undo development reuse."]}
    (out/"results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__": main()
