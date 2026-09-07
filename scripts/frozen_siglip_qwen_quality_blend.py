"""Fixed quality-only blends of frozen SigLIP and Qwen CatBoost predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quality_stats(truth: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    return {
        "fp": int(((predicted == 1) & (truth == 0)).sum()),
        "fn": int(((predicted == 0) & (truth == 1)).sum()),
        "tp": int(((predicted == 1) & (truth == 1)).sum()),
        "tn": int(((predicted == 0) & (truth == 0)).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config
    cfg = json.loads(config_path.read_text())
    output = Path(cfg["output"])
    if (output / "results.json").exists():
        raise FileExistsError("refusing to overwrite completed result")
    manifest_path = Path(cfg["manifest"])
    manifest = json.loads(manifest_path.read_text())
    parts = manifest["parts"]
    ids = np.asarray(sum((parts[name]["ids"] for name in ("train", "calibration", "screen")), []), dtype=str)
    if len(ids) != len(set(ids)) or [len(parts[name]["ids"]) for name in ("train", "calibration", "screen")] != [1553, 500, 1021]:
        raise ValueError("fixed split contract")
    labels_path = Path(cfg["labels"])
    y = pd.read_csv(labels_path, dtype={"item_id": str}).set_index("item_id").loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    calibration, screen = slice(1553, 2053), slice(2053, None)
    output.mkdir(parents=True, exist_ok=True)
    records, saved = [], {}
    source_hashes = {"manifest": digest(manifest_path), "labels": digest(labels_path), "config": digest(config_path), "runner": digest(__file__)}
    for seed in cfg["seeds"]:
        baseline_path = Path(cfg["baseline"][str(seed)])
        expert_path = Path(cfg["qwen_quality_expert"][str(seed)])
        baseline_data = np.load(baseline_path, allow_pickle=False)
        if set(baseline_data.files) != {"probabilities", "thresholds", "alpha", "rule"}:
            raise ValueError("unexpected frozen baseline schema")
        baseline_p = np.asarray(baseline_data["probabilities"], dtype=np.float32)
        baseline_thresholds = np.asarray(baseline_data["thresholds"], dtype=np.float32)
        baseline_alpha, baseline_rule = float(baseline_data["alpha"]), str(baseline_data["rule"])
        if baseline_p.shape != (3074, 11) or baseline_thresholds.shape != (11,):
            raise ValueError("baseline dimensions")
        expert = np.load(expert_path, allow_pickle=False)
        expected_ids = ids[1553:]
        if (expert["probabilities"].shape != (1521, 11) or
                expert["calibration_ids"].astype(str).tolist() != expected_ids[:500].tolist() or
                expert["screen_ids"].astype(str).tolist() != expected_ids[500:].tolist()):
            raise ValueError("quality expert IDs/dimensions")
        expert_q = np.asarray(expert["quality_probability"], dtype=np.float32)
        if expert_q.shape != (1521,) or not np.isfinite(expert_q).all():
            raise ValueError("quality expert probabilities")
        baseline_binary = enforce_quality_consistency(baseline_p[screen], baseline_alpha, baseline_rule) >= baseline_thresholds
        replay_alpha, replay_rule, replay_thresholds, _ = optimize_quality_blend(y[calibration], baseline_p[calibration])
        replay_binary = enforce_quality_consistency(baseline_p[screen], replay_alpha, replay_rule) >= replay_thresholds
        if not np.array_equal(baseline_binary, replay_binary):
            raise AssertionError("strong baseline calibration does not replay")
        baseline_metrics = competition_score(y[screen], baseline_binary)
        source_hashes[f"baseline_{seed}"] = digest(baseline_path)
        source_hashes[f"expert_{seed}"] = digest(expert_path)
        for arm, weights in cfg["recipes"].items():
            mixed = baseline_p[1553:].copy()
            mixed[:, -1] = weights["siglip"] * baseline_p[1553:, -1] + weights["qwen_quality_only"] * expert_q
            alpha, rule, thresholds, calibration_metrics = optimize_quality_blend(y[calibration], mixed[:500])
            candidate_binary = enforce_quality_consistency(mixed[500:], alpha, rule) >= thresholds
            if not np.array_equal(candidate_binary[:, :-1], baseline_binary[:, :-1]):
                raise AssertionError("strong baseline defects changed")
            metrics = competition_score(y[screen], candidate_binary)
            q_truth = y[screen, -1]
            baseline_quality = baseline_binary[:, -1]
            candidate_quality = candidate_binary[:, -1]
            deltas = np.empty(cfg["bootstrap"]["draws"], dtype=np.float64)
            rng = np.random.default_rng(cfg["bootstrap"]["seed"] + seed + int(round(100 * weights["qwen_quality_only"])))
            for i in range(len(deltas)):
                draw = rng.integers(0, len(q_truth), len(q_truth))
                deltas[i] = competition_score(y[screen][draw], candidate_binary[draw])["score"] - competition_score(y[screen][draw], baseline_binary[draw])["score"]
            saved[f"baseline_binary_seed{seed}"] = baseline_binary
            saved[f"{arm}_binary_seed{seed}"] = candidate_binary
            saved[f"{arm}_quality_probability_seed{seed}"] = mixed[500:, -1]
            records.append({
                "seed": seed, "recipe": arm, "weights": weights,
                "baseline_metrics_replay": baseline_metrics, "metrics": metrics,
                "score_delta": metrics["score"] - baseline_metrics["score"],
                "quality_f1_delta": metrics["quality_f1"] - baseline_metrics["quality_f1"],
                "quality_average_precision": float(average_precision_score(q_truth, mixed[500:, -1])),
                "baseline_quality_average_precision": float(average_precision_score(q_truth, baseline_p[screen, -1])),
                "quality_average_precision_delta": float(average_precision_score(q_truth, mixed[500:, -1]) - average_precision_score(q_truth, baseline_p[screen, -1])),
                "baseline_quality_confusion": quality_stats(q_truth, baseline_quality),
                "candidate_quality_confusion": quality_stats(q_truth, candidate_quality),
                "quality_changes": {
                    "corrected_fp": int(((baseline_quality == 1) & (candidate_quality == 0) & (q_truth == 0)).sum()),
                    "corrected_fn": int(((baseline_quality == 0) & (candidate_quality == 1) & (q_truth == 1)).sum()),
                    "introduced_fp": int(((baseline_quality == 0) & (candidate_quality == 1) & (q_truth == 0)).sum()),
                    "introduced_fn": int(((baseline_quality == 1) & (candidate_quality == 0) & (q_truth == 1)).sum()),
                },
                "calibration": {"method": "optimize_quality_blend", "alpha": alpha, "rule": rule,
                                "thresholds": thresholds.tolist(), "metrics_reused_for_threshold_selection": calibration_metrics},
                "invariants": {"strong_baseline_calibration_replay_exact": True,
                               "ten_defect_screen_binaries_exact": True},
                "paired_screen_bootstrap95": np.quantile(deltas, [0.025, 0.975]).tolist(),
            })
    np.savez_compressed(output / "predictions.npz", calibration_ids=ids[1553:2053], screen_ids=ids[2053:], calibration_y=y[calibration], screen_y=y[screen], **saved)
    result = {"status": "completed", "rows": {"train": 1553, "calibration": 500, "screen": 1021},
              "recipes_predeclared": cfg["recipes"], "records": records, "source_sha256": source_hashes,
              "note": "Fixed two-recipe development-screen complementarity check. Weights are predeclared; each recipe recalibrates only on calibration500. Bootstrap is paired and conditional on fixed models/recipes."}
    output.joinpath("results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"records": [{key: value for key, value in row.items() if key in ("seed", "recipe", "score_delta", "paired_screen_bootstrap95")} for row in records]}, indent=2))


if __name__ == "__main__":
    main()
