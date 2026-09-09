"""Independent artifact replay for the completed tail-moment ablation."""
import argparse, hashlib, json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from src.block_calibration_v2 import fit_block_calibration_v2, apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score_fast(y, b):
    terms = []
    for j in range(11):
        tp = np.count_nonzero((y[:, j] == 1) & (b[:, j] == 1))
        fp = np.count_nonzero((y[:, j] == 0) & (b[:, j] == 1))
        fn = np.count_nonzero((y[:, j] == 1) & (b[:, j] == 0))
        terms.append(0.0 if 2*tp+fp+fn == 0 else 2*tp/(2*tp+fp+fn))
    support = y[:, :10].sum(0).astype(float)
    defects = float(np.dot(terms[:10], support) / support.sum())
    return 10.0 * (terms[10] + defects)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True, type=Path)
    cfg = json.loads(ap.parse_args().config.read_text())
    result_path, pred_path = map(Path, [cfg["results"], cfg["predictions"]])
    primary = json.loads(result_path.read_text()); z = np.load(pred_path, allow_pickle=False)
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    parts = {k: np.asarray(manifest["parts"][k]["ids"]) for k in ("train", "calibration", "screen")}
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    checks = {
        "predictions_sha256_exact": sha(pred_path) == primary["predictions_sha256"],
        "config_sha256_exact": sha(cfg["run_config"]) == primary["config_sha256"],
        "split_ids_exact": all(np.array_equal(z[("cal_ids" if k == "calibration" else k+"_ids")], v) for k,v in parts.items()),
        "splits_disjoint_cover3074": len(set(np.concatenate(list(parts.values())).tolist())) == 3074,
        "cal_labels_exact": np.array_equal(z["cal_labels"], labels.loc[parts["calibration"], TARGET_COLUMNS].to_numpy(np.int8)),
        "screen_labels_exact": np.array_equal(z["screen_labels"], labels.loc[parts["screen"], TARGET_COLUMNS].to_numpy(np.int8)),
    }
    records, by = [], {(r["arm"], r["seed"]): r for r in primary["records"]}
    for arm in ("all_cleaned808", "no_tail_moments"):
        for seed in (42, 43):
            name = f"{arm}_seed{seed}"; old = by[(arm, seed)]
            pc, ps, bs = z[name+"_p_cal"], z[name+"_p_screen"], z[name+"_b_screen"]
            recipe = fit_block_calibration_v2(z["cal_labels"], pc, pc[:, :10])
            replay = apply_block_calibration_v2(ps, ps[:, :10], recipe)
            metric = competition_score(z["screen_labels"], replay)
            adj = enforce_quality_consistency(ps, recipe["quality"]["alpha"], recipe["quality"]["rule"])[:, -1]
            per_f1 = [float(f1_score(z["screen_labels"][:,j], replay[:,j], zero_division=0)) for j in range(11)]
            per_ap = [float(average_precision_score(z["screen_labels"][:,j], ps[:,j])) for j in range(11)]
            records.append({"arm":arm,"seed":seed,"recipe_exact":recipe==old["calibration"],
                "binary_exact":np.array_equal(replay,bs),"score":metric["score"],
                "score_abs_error":abs(metric["score"]-old["metrics"]["score"]),
                "manual_score_abs_error":abs(score_fast(z["screen_labels"],replay)-metric["score"]),
                "per_label_f1_max_abs_error":max(abs(per_f1[j]-old["per_label"][TARGET_COLUMNS[j]]["f1"]) for j in range(11)),
                "per_label_raw_ap_max_abs_error":max(abs(per_ap[j]-old["per_label"][TARGET_COLUMNS[j]]["ap_raw"]) for j in range(11)),
                "quality_reconciled_ap_abs_error":abs(float(average_precision_score(z["screen_labels"][:,-1],adj))-old["quality_ap_reconciled"]),
                "model_sha256_exact":sha(old["model_path"])==old["model_sha256"],
                "preprocessing_sha256_exact":sha(old["preprocessing_path"])==old["preprocessing_sha256"],
                "tree_count":old["tree_count"],"columns":old["columns"]})
    rng=np.random.default_rng(cfg["bootstrap_seed"]); n=len(z["screen_labels"]); cis=[]
    for seed in (42,43):
        a=z[f"all_cleaned808_seed{seed}_b_screen"]; b=z[f"no_tail_moments_seed{seed}_b_screen"]
        delta=np.empty(cfg["bootstrap_replicates"])
        for i in range(len(delta)):
            ix=rng.integers(0,n,n); delta[i]=score_fast(z["screen_labels"][ix],b[ix])-score_fast(z["screen_labels"][ix],a[ix])
        cis.append({"seed":seed,"delta":score_fast(z["screen_labels"],b)-score_fast(z["screen_labels"],a),
                    "conditional_percentile_95_ci":[float(x) for x in np.quantile(delta,[.025,.975])],
                    "positive_fraction":float(np.mean(delta>0))})
    checks["all_record_replays_pass"] = all(all(r[k] for k in ("recipe_exact","binary_exact","model_sha256_exact","preprocessing_sha256_exact")) and r["score_abs_error"]<1e-12 and r["manual_score_abs_error"]<1e-12 and r["per_label_f1_max_abs_error"]<1e-12 and r["per_label_raw_ap_max_abs_error"]<1e-12 and r["quality_reconciled_ap_abs_error"]<1e-12 for r in records)
    out={"status":"pass" if all(checks.values()) else "fail","checks":checks,"records":records,"paired_bootstrap":cis,
         "input_sha256":{"results":sha(result_path),"predictions":sha(pred_path),"manifest":sha(cfg["manifest"]),"labels":sha(cfg["labels"]),"run_config":sha(cfg["run_config"])},
         "interpretation":"Removing 56 named skew/kurtosis columns after train-only cleaning did not improve score in either seed; this reused screen is development evidence and the comparator is not production stack7."}
    op=Path(cfg["output"]); op.mkdir(parents=True,exist_ok=True); (op/"results.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__ == "__main__": main()
