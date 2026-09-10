"""Describe true-good recall losses using actual training-only visual neighbors."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.analyze_stack7_neighborhoods import descriptors, sha
from src.config import TARGET_COLUMNS


def validate_ids(query_ids, reference_ids, excluded_ids, all_label_ids):
    sets = [set(x) for x in (query_ids, reference_ids, excluded_ids, all_label_ids)]
    for ids, unique in zip((query_ids, reference_ids, excluded_ids, all_label_ids), sets):
        if len(ids) != len(unique):
            raise ValueError("duplicate ID")
    query, reference, excluded, labels = sets
    if reference & excluded or query & (reference | excluded):
        raise ValueError("training/calibration/screen/query overlap")
    if query != labels - reference - excluded or not (reference | excluded) <= labels:
        raise ValueError("query must be exact complement of original model split")


def neighbor_statistics(query, reference, reference_good, k=10, good_k=5, chunk=256):
    """Every neighbor index is into the provided actual training reference only."""
    reference_good = np.asarray(reference_good, dtype=bool)
    if len(reference) < k or reference_good.sum() < good_k or reference_good.all():
        raise ValueError("insufficient reference labels")
    indices = np.empty((len(query), k), np.int64)
    values = np.empty((len(query), k), np.float32)
    statistics = np.empty((len(query), 5), np.float32)
    for start in range(0, len(query), chunk):
        stop = min(len(query), start + chunk)
        cosine = query[start:stop] @ reference.T
        if not np.isfinite(cosine).all():
            raise ValueError("nonfinite cosine")
        # Stable order makes ties deterministic in manifest reference order.
        nearest = np.argsort(-cosine, axis=1, kind="stable")[:, :k]
        indices[start:stop] = nearest
        values[start:stop] = np.take_along_axis(cosine, nearest, axis=1)
        good = cosine[:, reference_good]
        best_good = good.max(axis=1)
        best_bad = cosine[:, ~reference_good].max(axis=1)
        top_good = np.sort(good, axis=1)[:, -good_k:].mean(axis=1)
        statistics[start:stop] = np.column_stack((
            reference_good[nearest].mean(axis=1), best_good, best_bad,
            best_good - best_bad, top_good))
    return indices, values, statistics


def make_cohorts(good, predictions, seeds):
    cohorts = {"all_extended_good": good.copy()}
    lost, retained = [], []
    for seed in seeds:
        baseline, candidate = (predictions[f"{arm}_{seed}_prediction"][:, -1].astype(bool)
                               for arm in ("last4", "all12"))
        seed_cohorts = {"lost": good & baseline & ~candidate,
                        "retained": good & baseline & candidate,
                        "recovered": good & ~baseline & candidate,
                        "persistent_miss": good & ~baseline & ~candidate}
        if not np.array_equal(sum(v.astype(int) for v in seed_cohorts.values()), good.astype(int)):
            raise ValueError("cohorts must partition true-good rows")
        cohorts.update({f"seed{seed}_{k}": v for k, v in seed_cohorts.items()})
        lost.append(seed_cohorts["lost"])
        retained.append(seed_cohorts["retained"])
    cohorts["lost_both_seeds"] = np.logical_and.reduce(lost)
    cohorts["lost_either_seed"] = np.logical_or.reduce(lost)
    cohorts["retained_both_seeds"] = np.logical_and.reduce(retained)
    return cohorts


def summary(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    result = {"rows": len(values), "finite_rows": len(finite), "missing_rows": len(values) - len(finite)}
    result.update(dict(zip(("q25", "median", "q75"),
                           np.quantile(finite, [.25, .5, .75]).tolist() if len(finite) else [None] * 3)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    output = Path(cfg["output"])
    if output.exists():
        raise FileExistsError(output)
    start = time.monotonic()
    for path, expected in cfg["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError("input SHA mismatch: " + path)
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    train_ids = np.array(manifest["parts"]["train"]["ids"], dtype=str)
    excluded = sum((manifest["parts"][part]["ids"] for part in ("calibration", "screen")), [])
    with np.load(cfg["binaries"], allow_pickle=False) as archive:
        ids = archive["item_id"].astype(str)
        predictions = {k: archive[k].copy() for k in archive.files if k != "item_id"}
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    validate_ids(ids, train_ids, excluded, labels.index.tolist())
    if len(ids) != cfg["expected_query_rows"] or len(train_ids) != cfg["expected_reference_rows"]:
        raise ValueError("unexpected split count")
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy()
    train_y = labels.loc[train_ids, TARGET_COLUMNS].to_numpy()
    if not np.isin(y, [0, 1]).all() or not np.isin(train_y, [0, 1]).all():
        raise ValueError("nonbinary labels")
    for matrix in predictions.values():
        if matrix.shape != y.shape or not np.isin(matrix, [0, 1]).all():
            raise ValueError("invalid prediction shape/value")
    good = y[:, -1].astype(bool)
    if not np.array_equal(good, y[:, :10].sum(axis=1) == 0):
        raise ValueError("quality/defect label relation changed")
    cohorts = make_cohorts(good, predictions, cfg["seeds"])
    raw_geometry = pd.read_csv(cfg["geometry"], dtype={"item_id": str}).set_index("item_id")
    if not raw_geometry.index.is_unique or not set(ids) <= set(raw_geometry.index):
        raise ValueError("geometry ID mismatch")
    geometry = raw_geometry.loc[ids, cfg["geometry_columns"]].to_numpy(dtype=float)
    output.mkdir(parents=True)
    cohort_table = pd.DataFrame({"item_id": ids, "quality": y[:, -1], **cohorts})
    cohort_table.to_csv(output / "cohorts.csv", index=False)
    reference_good = train_y[:, -1].astype(bool)
    columns = ["top10_good_fraction", "nearest_good_cosine", "nearest_bad_cosine",
               "good_minus_bad_cosine", "top5_good_mean_cosine"]
    all_summaries, zero_frequencies, metadata, embeddings = [], [], {}, {}
    with threadpool_limits(limits=cfg["threads"]):
        ordered_ids = np.concatenate((train_ids, ids))
        for name, cache in cfg["caches"].items():
            embeddings[name], metadata[name] = descriptors(cache, ordered_ids)
        embeddings["equal_concat"] = np.concatenate(list(embeddings.values()), axis=1) / np.sqrt(len(embeddings))
        for name, x in embeddings.items():
            neighbors, similarity, statistics = neighbor_statistics(
                x[len(train_ids):], x[:len(train_ids)], reference_good,
                cfg["neighbors"], cfg["good_neighbors"], cfg["chunk_rows"])
            np.savez_compressed(output / f"{name}_neighbors.npz", item_id=ids,
                                reference_id=train_ids, neighbor_index=neighbors, similarity=similarity,
                                statistics=statistics, statistic_columns=np.array(columns))
            for cohort, mask in cohorts.items():
                for j, column in enumerate(columns):
                    all_summaries.append({"cohort": cohort, "source": name, "feature": column,
                                          **summary(statistics[mask, j])})
                count = int((statistics[mask, 0] == 0).sum())
                zero_frequencies.append({"cohort": cohort, "source": name, "rows": int(mask.sum()),
                                         "zero_good_top10": count,
                                         "fraction": count / int(mask.sum()) if mask.any() else None})
    geometry_summaries = [{"cohort": cohort, "feature": feature, **summary(geometry[mask, j])}
                          for cohort, mask in cohorts.items() for j, feature in enumerate(cfg["geometry_columns"])]
    pd.DataFrame(all_summaries).to_csv(output / "visual_summaries.csv", index=False)
    pd.DataFrame(zero_frequencies).to_csv(output / "zero_good_neighbors.csv", index=False)
    pd.DataFrame(geometry_summaries).to_csv(output / "geometry_summaries.csv", index=False)
    result = {"status": "completed", "created_at": datetime.now(timezone.utc).isoformat(),
              "reference_rows": len(train_ids), "reference_good": int(reference_good.sum()),
              "query_rows": len(ids), "query_good": int(good.sum()),
              "cohorts": {k: int(v.sum()) for k, v in cohorts.items()},
              "descriptor_metadata": metadata, "visual_summaries": all_summaries,
              "zero_good_neighbors": zero_frequencies, "geometry_summaries": geometry_summaries,
              "seconds": time.monotonic() - start, "config_sha256": sha(args.config),
              "runner_sha256": sha(__file__),
              "limitations": cfg["limitations"]}
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    artifact_sha = {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()}
    (output / "complete.json").write_text(json.dumps({"status": "completed", "artifact_sha256": artifact_sha,
        "input_sha256": cfg["input_sha256"], "config_sha256": sha(args.config)}, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "reference_good", "query_good", "cohorts", "seconds")}))


if __name__ == "__main__":
    main()
