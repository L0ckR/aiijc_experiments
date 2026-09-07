"""Quality-only CatBoost replacement over fixed r02 multimodal predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "4")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def digest(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            hasher.update(block)
    return hasher.hexdigest()


def pool(cache: str | Path, ids: list[str]) -> np.ndarray:
    cache = Path(cache)
    metadata = json.loads((cache / "train_complete.json").read_text())
    raw = np.load(cache / "train.npy", mmap_mode="r", allow_pickle=False)
    cache_ids = pd.read_csv(cache / "train_ids.csv", dtype={"item_id": str}).item_id
    index = pd.Index(cache_ids).get_indexer(ids)
    if (metadata.get("rows") != len(cache_ids) or not cache_ids.is_unique or
            (index < 0).any() or raw.shape[0] != len(cache_ids) or raw.ndim != 3):
        raise ValueError(f"cache contract {cache}")
    values = np.asarray(raw[index], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite {cache}")
    return np.concatenate((values.mean(1), values.max(1), values.std(1, ddof=1)), axis=1)


def persist_partial(output: Path, records: list[dict], timings: list[dict], started: float) -> None:
    output.joinpath("partial_results.json").write_text(json.dumps({
        "status": "running_or_interrupted", "completed_arms": records,
        "seconds": time.monotonic() - started,
    }, indent=2) + "\n")
    output.joinpath("timings.json").write_text(json.dumps({
        "completed_arms": timings, "elapsed_seconds": time.monotonic() - started,
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output, models = Path(config["output"]), Path(config["models"])
    if (output / "results.json").exists() or models.exists():
        raise FileExistsError("fresh measured result/models required")

    manifest_path = Path(config["manifest"])
    manifest = json.loads(manifest_path.read_text())
    ids = sum((manifest["parts"][part]["ids"] for part in ("train", "calibration", "screen")), [])
    if [len(manifest["parts"][part]["ids"]) for part in ("train", "calibration", "screen")] != [1553, 500, 1021] or len(ids) != len(set(ids)):
        raise ValueError("fixed split")
    labels_path = Path(config["labels"])
    labels = pd.read_csv(labels_path, dtype={"item_id": str}).set_index("item_id").loc[ids, TARGET_COLUMNS].to_numpy(np.int8)

    siglip = pool(config["siglip_cache"], ids)
    dino = pool(config["dino_cache"], ids)
    geometry_npz = np.load(config["geometry_package"], allow_pickle=False)
    geometry = np.asarray(geometry_npz["g"], dtype=np.float32)
    if (geometry_npz["ids"].astype(str).tolist() != ids or geometry.shape != (3074, 766) or
            not np.array_equal(geometry_npz["y"].astype(np.int8), labels)):
        raise ValueError("geometry contract")
    common = np.concatenate((siglip, dino, geometry), axis=1)

    qwen_ids = pd.read_csv(Path(config["qwen_cache"]) / "ids.csv", dtype={"item_id": str}).item_id
    qwen_raw = np.load(Path(config["qwen_cache"]) / "features.npy", mmap_mode="r", allow_pickle=False)
    qwen_index = pd.Index(qwen_ids).get_indexer(ids)
    if not qwen_ids.is_unique or (qwen_index < 0).any() or qwen_raw.shape != (3074, 3, 1536):
        raise ValueError("qwen cache contract")
    qwen = np.asarray(qwen_raw[qwen_index], dtype=np.float32).reshape(3074, 4608)
    arms = {"siglip_dino_geometry": common, "siglip_dino_geometry_qwen": np.concatenate((common, qwen), axis=1)}
    if common.shape[1] != 13822 or arms["siglip_dino_geometry_qwen"].shape[1] != 18430:
        raise ValueError("unexpected direct pooled dimensions")

    source_dir = Path(config["r02_predictions"])
    output.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True)
    records, timings, saved = [], [], {}
    started = time.monotonic()
    for seed in config["seeds"]:
        for arm, features in arms.items():
            arm_started = time.monotonic()
            source_path = source_dir / f"{arm}_seed{seed}.npz"
            source = np.load(source_path, allow_pickle=False)
            source_probabilities = np.asarray(source["probabilities"], dtype=np.float32)
            if (source_probabilities.shape != (1521, 11) or
                    source["calibration_ids"].astype(str).tolist() != ids[1553:2053] or
                    source["screen_ids"].astype(str).tolist() != ids[2053:]):
                raise ValueError(f"r02 source contract {source_path}")

            model = CatBoostClassifier(
                loss_function="Logloss", iterations=600, depth=6, learning_rate=0.05,
                l2_leaf_reg=10, border_count=64, rsm=0.125, random_seed=seed,
                thread_count=4, task_type="CPU", verbose=False, allow_writing_files=False,
            )
            model.fit(features[:1553], labels[:1553, -1])
            quality_probability = np.asarray(model.predict_proba(features[1553:])[:, 1], dtype=np.float32)
            if quality_probability.shape != (1521,) or not np.isfinite(quality_probability).all():
                raise ValueError("quality probabilities")
            probabilities = source_probabilities.copy()
            probabilities[:, -1] = quality_probability
            alpha, rule, thresholds, calibration_metrics = optimize_quality_blend(labels[1553:2053], probabilities[:500])
            binary = enforce_quality_consistency(probabilities[500:], alpha, rule) >= thresholds
            source_binary = enforce_quality_consistency(source_probabilities[500:], float(source["alpha"]), str(source["rule"])) >= source["thresholds"]
            defect_probabilities_exact = np.array_equal(probabilities[:, :-1], source_probabilities[:, :-1])
            defect_binaries_exact = np.array_equal(binary[:, :-1], source_binary[:, :-1])
            if not defect_probabilities_exact or not defect_binaries_exact:
                raise AssertionError("r02 ten-defect probabilities/binaries changed")
            metrics = competition_score(labels[2053:], binary)
            model_path = models / f"{arm}_seed{seed}.cbm"
            model.save_model(model_path)
            key = f"{arm}_seed{seed}"
            saved[key] = probabilities
            np.savez_compressed(
                output / f"{key}.npz", calibration_ids=np.asarray(ids[1553:2053]), screen_ids=np.asarray(ids[2053:]),
                probabilities=probabilities, defect_probabilities=probabilities[:, :-1], quality_probability=quality_probability,
                screen_binary=binary, source_r02_defect_probabilities=source_probabilities[:, :-1],
                source_r02_screen_defect_binary=source_binary[:, :-1], alpha=alpha, rule=rule, thresholds=thresholds,
            )
            record = {
                "seed": seed, "arm": arm, "input_dimensions": int(features.shape[1]),
                "screen_metrics": metrics,
                "quality_average_precision": float(average_precision_score(labels[2053:, -1], quality_probability[500:])),
                "calibration": {"method": "optimize_quality_blend", "alpha": alpha, "rule": rule,
                                "thresholds": thresholds.tolist(), "metrics_reused_for_threshold_selection": calibration_metrics},
                "invariants": {"r02_defect_probabilities_exact": defect_probabilities_exact,
                               "r02_ten_defect_binaries_exact": defect_binaries_exact},
                "model_sha256": digest(model_path), "source_r02_npz_sha256": digest(source_path),
            }
            records.append(record)
            timings.append({"seed": seed, "arm": arm, "seconds": time.monotonic() - arm_started})
            persist_partial(output, records, timings, started)
            print(json.dumps({"seed": seed, "arm": arm, "metrics": metrics,
                              "quality_average_precision": record["quality_average_precision"]}), flush=True)

    np.savez_compressed(output / "primary_predictions.npz", calibration_ids=np.asarray(ids[1553:2053]), screen_ids=np.asarray(ids[2053:]),
                        calibration_y=labels[1553:2053], screen_y=labels[2053:], **saved)
    r02_scores = config["matched_r02_scores"]
    frozen_scores = config["strongfrozen_siglip_selected_scores"]
    for record in records:
        seed_key = str(record["seed"])
        score = record["screen_metrics"]["score"]
        record["delta_vs_matched_r02"] = score - r02_scores[record["arm"]][seed_key]
        record["delta_vs_strongfrozen_siglip_selected"] = score - frozen_scores[seed_key]
    result = {
        "protocol": "Binary Logloss quality-only CatBoost replaces only p11. The ten defect probabilities are copied from the corresponding r02 MultiLogloss NPZ; calibration500-only optimize_quality_blend is rerun on the combined 11-column matrix.",
        "rows": {"train": 1553, "calibration": 500, "screen": 1021}, "records": records,
        "mean_delta_vs_matched_r02": float(np.mean([x["delta_vs_matched_r02"] for x in records])),
        "seconds": time.monotonic() - started,
        "source_sha256": {"manifest": digest(manifest_path), "labels": digest(labels_path),
                          "runner": digest(Path(__file__)), "r02_results": digest(source_dir / "results.json")},
        "primary_predictions_sha256": digest(output / "primary_predictions.npz"),
    }
    output.joinpath("results.json").write_text(json.dumps(result, indent=2) + "\n")
    output.joinpath("timings.json").write_text(json.dumps({"completed_arms": timings, "elapsed_seconds": result["seconds"]}, indent=2) + "\n")
    print(json.dumps({"mean_delta_vs_matched_r02": result["mean_delta_vs_matched_r02"], "seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
