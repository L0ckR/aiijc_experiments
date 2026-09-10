"""Independent saved-array audit for the nested Stack7/KD quality mixture."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from src.block_calibration_v2 import apply_block_calibration_v2, enforce_quality_consistency, fit_block_calibration_v2

RUN = ROOT / "experiments/ensembles/reports/20260910_stack7_kd_quality_nested_r01"
TARGETS = ["OUTPUT:abstract", "OUTPUT:artifacts", "OUTPUT:intersection", "OUTPUT:lowpoly", "OUTPUT:noisy", "OUTPUT:open", "OUTPUT:partial", "OUTPUT:scale", "OUTPUT:set", "OUTPUT:simple", "OUTPUT:quality"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(y, b):
    y = np.asarray(y, dtype=np.int8); b = np.asarray(b, dtype=np.int8)
    tp = ((y == 1) & (b == 1)).sum(0); fp = ((y == 0) & (b == 1)).sum(0); fn = ((y == 1) & (b == 0)).sum(0)
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros(11), where=den != 0)
    support = (tp + fn)[:10]
    defect = float((f1[:10] * support).sum() / support.sum())
    return {"quality_f1": float(f1[10]), "artefacts_f1": defect, "score": float(10 * (f1[10] + defect)), "tp": tp.tolist(), "fp": fp.tolist(), "fn": fn.tolist()}


def close(a, b):
    for key in ("quality_f1", "artefacts_f1", "score"):
        assert abs(a[key] - b[key]) <= 1e-12, (key, a[key], b[key])
    for key in ("tp", "fp", "fn"):
        assert a[key] == b[key], key


def main():
    out = RUN / "independent_audit/results.json"
    assert not out.exists(), f"refuse overwrite: {out}"
    cfg_path = RUN / "config.json"; cfg = json.loads(cfg_path.read_text()); result_path = RUN / "output/results.json"; producer = json.loads(result_path.read_text())
    assert sha(cfg_path) == "356cf73a391d5429b74cefd453e1b3a57b7025c46948cd027db34357f5416a86"
    assert sha(result_path) == "c0cef61bc0c7d18566523cc51f326424065a96c6ee2cad2099f521080897c694"
    assert producer["source_sha256"] == cfg["input_sha256"]["scripts/evaluate_stack7_kd_quality_nested_r01.py"]
    for path, expected in cfg["input_sha256"].items(): assert sha(ROOT / path) == expected, path
    splits = json.loads((ROOT / cfg["splits"]).read_text()); stack = np.load(ROOT / cfg["stack_predictions"], allow_pickle=False); kd = np.load(ROOT / cfg["kd_predictions"], allow_pickle=False)
    raw_path = RUN / "output/raw_before_calibration.npz"; bin_path = RUN / "output/binaries_before_held.npz"; recipe_path = RUN / "output/recipes.json"
    raw = np.load(raw_path, allow_pickle=False); saved = np.load(bin_path, allow_pickle=False); recipes = json.loads(recipe_path.read_text())
    raw_gate = json.loads((RUN / "output/raw_complete.json").read_text()); recipe_gate = json.loads((RUN / "output/recipes_complete.json").read_text())
    assert raw_gate["sha256"] == sha(raw_path) and raw_gate["config_sha256"] == sha(cfg_path)
    assert recipe_gate == {"raw_sha256": sha(raw_path), "binary_sha256": sha(bin_path), "recipes_sha256": sha(recipe_path)}
    ids = list(map(str, splits["item_ids"])); assert list(map(str, saved["item_id"])) == ids and list(map(str, stack["item_id"])) == ids and list(map(str, kd["pooled_item_id"])) == ids
    loc = {x: i for i, x in enumerate(ids)}; baseline = np.asarray(stack["stack7_binary"], dtype=np.int8); reconstructed = {k: baseline.copy() for k in ("stack7", "seed42", "seed43", "mean42_43")}; fold = np.full(8964, -1, np.int8)
    frame = pd.read_csv(ROOT / cfg["labels"])
    frame["item_id"] = frame["item_id"].astype(str)
    frame = frame.set_index("item_id"); y = frame.loc[ids, TARGETS].to_numpy(np.int8)
    diagnostics = {}; checked = []
    for outer in splits["outer_splits"]:
        o = int(outer["outer"]); cal = list(map(str, outer["cal_ids"])); held = list(map(str, outer["held_ids"])); local_ids = cal + held
        assert list(map(str, kd[f"o{o}_item_id"])) == local_ids
        ix = np.asarray([loc[x] for x in held]); fold[ix] = o
        stack_q = np.concatenate([stack[f"o{o}_stack7_cal_q"], stack[f"o{o}_stack7_held_q"]]).astype(np.float64)
        stack_d_cal = np.asarray(stack[f"o{o}_stack7_cal_d"], dtype=np.float64); stack_d_held = np.asarray(stack[f"o{o}_stack7_held_d"], dtype=np.float64)
        yc = frame.loc[cal, TARGETS].to_numpy(np.int8); yh = y[ix]
        values = {f"seed{s}": np.asarray(kd[f"o{o}_stack7_kd_seed{s}_raw"], dtype=np.float64) for s in (42, 43)}; values["mean42_43"] = (values["seed42"] + values["seed43"]) / 2
        for name, kval in values.items():
            key = f"o{o}_{name}"; mixed = .8 * stack_q + .2 * kval
            assert np.array_equal(raw[key], mixed)
            fresh = fit_block_calibration_v2(yc, mixed[:len(cal)], stack_d_cal)
            assert fresh == recipes[key]
            bits = apply_block_calibration_v2(mixed[len(cal):], stack_d_held, fresh)
            assert np.array_equal(bits[:, :10], baseline[ix, :10]); assert np.array_equal(saved[name][ix], bits)
            reconstructed[name][ix] = bits; checked.append(key)
        if o == 1:
            diagnostics["outer1"] = {}
            for name, q in {"stack7": stack_q[len(cal):], **{n: .8 * stack_q[len(cal):] + .2 * v[len(cal):] for n, v in values.items()}}.items():
                if name == "stack7":
                    reconciled = np.asarray(stack["stack7_probability"], dtype=np.float64)[ix, 10]
                else:
                    rec = recipes[f"o1_{name}"]; reconciled = enforce_quality_consistency(q, rec["quality"]["alpha"], rec["quality"]["rule"])[:, 10]
                diagnostics["outer1"][name] = {"raw_quality_ap": float(average_precision_score(yh[:, 10], q[:, 10])), "reconciled_quality_ap": float(average_precision_score(yh[:, 10], reconciled)), "quality_f1": score(yh, reconstructed[name][ix])["quality_f1"], "recipe_quality": (None if name == "stack7" else recipes[f"o1_{name}"]["quality"])}
    assert set(fold.tolist()) == {0, 1, 2} and len(checked) == 9
    audited = {}
    for name, bits in reconstructed.items():
        assert np.array_equal(saved[name], bits); audited[name] = score(y, bits); close(audited[name], producer["pooled"][name])
        for o in range(3): close(score(y[fold == o], bits[fold == o]), producer["per_outer"][str(o)][name])
    deltas = {name: audited[name]["score"] - audited["stack7"]["score"] for name in ("seed42", "seed43", "mean42_43")}
    for name, value in deltas.items(): assert abs(value - producer["score_delta"][name]) <= 1e-12
    assert producer["candidate_criterion_met"] is False and deltas["mean42_43"] < 0
    payload = {"status": "passed", "audit_source_sha256": sha(__file__), "producer_source_sha256": producer["source_sha256"], "producer_config_sha256": sha(cfg_path), "producer_results_sha256": sha(result_path), "raw_sha256": sha(raw_path), "binaries_sha256": sha(bin_path), "recipes_sha256": sha(recipe_path), "checks": {"raw_mixtures_exact": 9, "recipes_refit_exact": 9, "quality_binaries_exact": 9, "stack7_defect_bits_exact": 9, "manual_pooled_and_outer_metrics_exact": True}, "pooled": audited, "score_delta": deltas, "primary": "mean42_43", "primary_criterion_met": False, "posthoc_note": "seed43 is positive but is not the predeclared primary and is not promoted.", "held_ap_diagnostic_not_for_selection": diagnostics}
    out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(payload, indent=2) + "\n"); print(json.dumps(payload))


if __name__ == "__main__": main()
