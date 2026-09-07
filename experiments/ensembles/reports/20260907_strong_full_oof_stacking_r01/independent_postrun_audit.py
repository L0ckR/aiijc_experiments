"""Independent deterministic replay audit for strong_full_oof_stacking_r01."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend

RUN = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recipe_equal(claimed, alpha, rule, threshold):
    return (claimed["alpha"] == alpha and claimed["rule"] == rule and
            np.allclose(claimed["thresholds"], threshold, rtol=0, atol=1e-15))


def main():
    cfg = json.loads((RUN / "config.json").read_text())
    results = json.loads((RUN / "results.json").read_text())
    saved = np.load(RUN / "predictions.npz", allow_pickle=False)
    raw = np.load(RUN / "raw_probabilities.npz", allow_pickle=False)
    splits = np.load(RUN / "splits.npz", allow_pickle=False)
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    ids = labels.index.to_numpy(str)
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    assert len(ids) == 8964 and np.array_equal(saved["item_id"].astype(str), ids)
    assert np.array_equal(raw["item_id"].astype(str), ids)
    assert np.array_equal(saved["y"], y) and np.array_equal(raw["y"], y)

    source = []
    for path in cfg["sources"]:
        frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
        assert frame.index.is_unique and set(frame.index) == set(ids)
        source.append(frame.loc[ids, ["p_" + c for c in TARGET_COLUMNS]].to_numpy(float))
    source = np.stack(source, axis=2)
    old = 0.5 * source[:, :, 0] + 0.5 * source[:, :, 1]
    defect = 0.45 * source[:, :, 0] + 0.45 * source[:, :, 1] + 0.10 * source[:, :, 2]
    partition = {(row["method"], row["outer"], row["seed"]): row for row in results["per_partition"]}
    replayed = {key: np.zeros_like(y) for key in saved.files if key not in ("item_id", "y")}
    split_count = 0
    recipe_count = 0
    for outer, (outer_train, held) in enumerate(calibration_splits(y)):
        for seed in cfg["seeds"]:
            fit, cal = train_test_split(outer_train, train_size=0.7, random_state=seed,
                                        stratify=y[outer_train, -1])
            for name, expected in (("fit", fit), ("cal", cal), ("held", held)):
                assert np.array_equal(splits[f"o{outer}_s{seed}_{name}"], expected)
                split_count += 1
            row = partition[("baseline", outer, seed)]
            a, rule, threshold, _ = optimize_quality_blend(y[cal], defect[cal])
            baseline = (enforce_quality_consistency(defect[held], a, rule) >= threshold).astype(np.int8)
            assert recipe_equal(row["defect_calibration"], a, rule, threshold)
            aq, ruleq, thresholdq, _ = optimize_quality_blend(y[cal], old[cal])
            quality = (enforce_quality_consistency(old[held], aq, ruleq) >= thresholdq).astype(np.int8)
            assert recipe_equal(row["quality_calibration"], aq, ruleq, thresholdq)
            baseline[:, -1] = quality[:, -1]
            replayed[f"baseline_s{seed}"][held] = baseline
            assert abs(competition_score(y[held], baseline)["score"] - row["metrics"]["score"]) < 1e-12
            recipe_count += 2
            for method in cfg["methods"]:
                key = f"{method}_s{seed}"
                pcal = raw[f"{key}_o{outer}_cal"]
                pheld = raw[f"{key}_o{outer}_held"]
                a, rule, threshold, _ = optimize_quality_blend(y[cal], pcal)
                candidate = (enforce_quality_consistency(pheld, a, rule) >= threshold).astype(np.int8)
                row = partition[(method, outer, seed)]
                assert recipe_equal(row["calibration"], a, rule, threshold)
                assert abs(competition_score(y[held], candidate)["score"] - row["metrics"]["score"]) < 1e-12
                replayed[key][held] = candidate
                recipe_count += 1
    assert split_count == 18 and recipe_count == 30
    for key, value in replayed.items():
        assert np.array_equal(value, saved[key]), key

    pooled = {row["name"]: row for row in results["pooled"]}
    recomputed = {}
    for key, prediction in replayed.items():
        seed = int(key.rsplit("_s", 1)[1])
        metrics = competition_score(y, prediction)
        delta = metrics["score"] - competition_score(y, replayed[f"baseline_s{seed}"])["score"]
        assert abs(metrics["score"] - pooled[key]["metrics"]["score"]) < 1e-12
        assert abs(delta - pooled[key]["delta"]) < 1e-12
        recomputed[key] = {"score": metrics["score"], "delta": delta}

    comparisons = {row["name"]: row for row in results["comparisons"]}
    for key, row in comparisons.items():
        seed = int(key.rsplit("_s", 1)[1])
        rng = np.random.default_rng(20260907)
        delta = []
        for _ in range(500):
            ix = rng.integers(0, len(y), len(y))
            delta.append(competition_score(y[ix], replayed[key][ix])["score"] -
                         competition_score(y[ix], replayed[f"baseline_s{seed}"][ix])["score"])
        assert np.allclose(np.quantile(delta, [0.025, 0.975]), row["conditional_bootstrap95"], rtol=0, atol=1e-12)

    for path, claimed in results["source_sha256"].items():
        assert sha(path) == claimed
    assert sha(RUN / "config.json") == results["config_sha256"]
    assert sha(ROOT / "scripts/strong_full_oof_stacking.py") == results["script_sha256"]
    model_paths = sorted(Path(cfg["models"]).glob("*"))
    assert len(model_paths) == 198 and all(path.is_file() for path in model_paths)
    model_hashes = {str(path): sha(path) for path in model_paths}
    model_manifest_sha256 = hashlib.sha256(
        "\n".join(f"{path}:{value}" for path, value in model_hashes.items()).encode()
    ).hexdigest()
    audit = {
        "status": "pass",
        "ids_labels_and_source_alignment": True,
        "saved_splits_exactly_reconstructed": split_count,
        "calibration_recipes_exactly_reconstructed": recipe_count,
        "saved_predictions_exactly_reconstructed": list(replayed),
        "pooled_scores_and_deltas_tolerance": 1e-12,
        "bootstrap_intervals_tolerance": 1e-12,
        "recomputed": recomputed,
        "model_file_count": len(model_paths),
        "model_manifest_sha256": model_manifest_sha256,
        "source_hashes_match": True,
        "baseline_contract": "defects 0.45 SigLIP + 0.45 DINO + 0.10 stat; quality 0.50 SigLIP + 0.50 DINO calibrated with its old 0.50/0.50 defect context",
        "leakage_finding": "Runner fit/cal/held use is disjoint and calibration uses ycal only. Base OOF original-fold training overlaps these new outer partitions and own-fold checkpoint selection is not nested.",
        "scientific_status": "development screen only; not nested stack generalization, independent validation, or an LB estimate"
    }
    (RUN / "independent_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
