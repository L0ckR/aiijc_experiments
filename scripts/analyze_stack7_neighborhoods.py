"""Descriptive, cross-fold frozen-embedding neighborhood audit of stack7 errors."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.config import TARGET_COLUMNS


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.any(norm <= 1e-12):
        raise ValueError("invalid or empty descriptor")
    return x / norm


def descriptors(cache, ids):
    cache = Path(cache)
    cache_ids = pd.read_csv(cache / "train_ids.csv", dtype={"item_id": str}).item_id
    if not cache_ids.is_unique:
        raise ValueError("duplicate cache ID")
    positions = pd.Index(cache_ids).get_indexer(ids)
    if np.any(positions < 0):
        raise ValueError("cache lacks requested ID")
    array = np.load(cache / "train.npy", mmap_mode="r")
    if array.ndim != 3 or len(array) != len(cache_ids):
        raise ValueError("expected per-view frozen descriptors")
    x = np.asarray(array[positions], dtype=np.float32)
    return normalize(normalize(x).mean(axis=1)), {"views": x.shape[1], "dimensions": x.shape[2]}


def crossfold_neighbors(x, folds, k, chunk):
    indices = np.empty((len(x), k), dtype=np.int64)
    similarities = np.empty((len(x), k), dtype=np.float32)
    for begin in range(0, len(x), chunk):
        end = min(begin + chunk, len(x))
        scores = x[begin:end] @ x.T
        scores[folds[begin:end, None] == folds[None, :]] = -np.inf
        candidates = np.argpartition(scores, -k, axis=1)[:, -k:]
        values = np.take_along_axis(scores, candidates, axis=1)
        order = np.argsort(-values, axis=1, kind="stable")
        indices[begin:end] = np.take_along_axis(candidates, order, axis=1)
        similarities[begin:end] = np.take_along_axis(values, order, axis=1)
    if not np.isfinite(similarities).all() or np.any(folds[indices] == folds[:, None]):
        raise ValueError("invalid cross-fold neighbors")
    return indices, similarities


def group_stats(mask, y, prediction):
    rows = int(mask.sum())
    if not rows:
        return {"rows": 0}
    q, p = y[mask, -1].astype(bool), prediction[mask, -1].astype(bool)
    fp, fn = int((~q & p).sum()), int((q & ~p).sum())
    return {"rows": rows, "good_rows": int(q.sum()), "quality_fp": fp, "quality_fn": fn,
            "quality_error_rate": float((q != p).mean()),
            "false_good_rate_among_bad": fp / max(1, int((~q).sum())),
            "missed_good_rate_among_good": fn / max(1, int(q.sum()))}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(); cfg = json.loads(args.config.read_text())
    output = Path(cfg["output"])
    if output.exists():
        raise FileExistsError(output)
    for path, digest in cfg["input_sha256"].items():
        if sha(path) != digest:
            raise ValueError("pinned input changed: " + path)
    start = time.monotonic()
    with np.load(cfg["predictions"], allow_pickle=False) as data:
        ids = data["item_id"].astype(str); y = data["labels"].copy()
        folds = data["outer_fold"].copy(); binary = data["stack7_binary"].copy()
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    if (len(ids) != cfg["expected_rows"] or len(set(ids)) != len(ids)
            or not np.array_equal(labels.loc[ids, TARGET_COLUMNS].to_numpy(), y)):
        raise ValueError("labels/ID alignment mismatch")
    if set(folds) != {0, 1, 2} or not np.isin(y, [0, 1]).all():
        raise ValueError("invalid fold/label contract")
    output.mkdir(parents=True)
    parts, metadata = [], []
    with threadpool_limits(limits=cfg["threads"]):
        for cache in cfg["caches"]:
            x, info = descriptors(cache, ids); parts.append(x); metadata.append({"cache": cache, **info})
        x = np.concatenate(parts, axis=1) / np.sqrt(len(parts))
        neighbors, similarity = crossfold_neighbors(x, folds, cfg["k"], cfg["chunk_rows"])
    neighbor_labels = y[neighbors]
    evidence = neighbor_labels.mean(axis=1)
    q_disagreement = np.mean(neighbor_labels[:, :, -1] != y[:, None, -1], axis=1)
    groups = {"all": np.ones(len(ids), bool), "all_neighbors_agree_with_quality": q_disagreement == 0,
              "mixed_quality_neighbors": (q_disagreement > 0) & (q_disagreement < 1),
              "all_neighbors_disagree_with_quality": q_disagreement == 1}
    table = []
    for name, mask in groups.items():
        for fold in [-1, 0, 1, 2]:
            selected = mask if fold == -1 else mask & (folds == fold)
            table.append({"group": name, "outer_fold": fold, **group_stats(selected, y, binary)})
    target_stats = []
    for j, target in enumerate(TARGET_COLUMNS):
        target_stats.append({"target": target, "positive_rows": int(y[:, j].sum()),
                             "nearest_label_disagreement": float((neighbor_labels[:, 0, j] != y[:, j]).mean()),
                             "mean10_label_disagreement": float((neighbor_labels[:, :, j] != y[:, None, j]).mean()),
                             "neighbor_label_frequency_auroc": float(roc_auc_score(y[:, j], evidence[:, j])),
                             "neighbor_label_frequency_ap": float(average_precision_score(y[:, j], evidence[:, j]))})
    nearest = neighbors[:, 0]
    pairs = pd.DataFrame({"item_id": ids, "neighbor_item_id": ids[nearest], "outer_fold": folds,
                          "neighbor_outer_fold": folds[nearest], "similarity": similarity[:, 0],
                          "quality": y[:, -1], "neighbor_quality": y[nearest, -1],
                          "stack7_quality": binary[:, -1], "quality_error": y[:, -1] != binary[:, -1],
                          "neighbor_good_fraction": evidence[:, -1], "quality_neighbor_disagreement": q_disagreement,
                          "labels_different": (y != y[nearest]).sum(axis=1)})
    pairs["true_defects"] = [";".join(TARGET_COLUMNS[j].removeprefix("OUTPUT:") for j in np.flatnonzero(row[:10])) for row in y]
    pairs["neighbor_defects"] = [";".join(TARGET_COLUMNS[j].removeprefix("OUTPUT:") for j in np.flatnonzero(row[:10])) for row in y[nearest]]
    pairs.to_csv(output / "nearest_pairs.csv", index=False)
    pairs[pairs.quality_error].sort_values(["quality_neighbor_disagreement", "similarity"], ascending=False).head(40).to_csv(output / "review_cases.csv", index=False)
    pd.DataFrame(table).to_csv(output / "quality_error_strata.csv", index=False)
    pd.DataFrame(target_stats).to_csv(output / "target_neighborhoods.csv", index=False)
    np.savez_compressed(output / "neighbors.npz", item_id=ids, indices=neighbors, similarities=similarity,
                        outer_fold=folds, label_frequency=evidence)
    result = {"status": "completed", "rows": len(ids), "descriptor": metadata, "neighbors_per_row": cfg["k"],
              "similarity_quantiles": dict(zip(["min", "q25", "median", "q75", "q95", "max"], np.quantile(similarity[:, 0], [0, .25, .5, .75, .95, 1]).tolist())),
              "quality_strata": table, "target_statistics": target_stats,
              "high_similarity_pairs": [{"minimum_similarity": threshold,
                    "directed_rows": int((similarity[:, 0] >= threshold).sum()),
                    "different_quality_rows": int(((similarity[:, 0] >= threshold) & (y[:, -1] != y[nearest, -1])).sum()),
                    "different_any_label_rows": int(((similarity[:, 0] >= threshold) & np.any(y != y[nearest], axis=1)).sum())}
                    for threshold in cfg["similarity_thresholds"]],
              "seconds": time.monotonic() - start, "config_sha256": sha(args.config), "runner_sha256": sha(__file__),
              "limitations": ["Descriptive posthoc audit on reused data, not independently validated score improvement.",
                              "Frozen pretrained mean-view similarity measures visual/semantic proximity, not geometric identity.",
                              "Label disagreement is not evidence of annotation error or an upper bound on achievable score.",
                              "All neighbors exclude the query outer fold; train-only labels, no test-label inference.",
                              "Uniform mean-view aggregation can hide a local defect; inspect representative raw render pairs before drawing conclusions."]}
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "REPORT.md").write_text("# Visual neighborhoods of current stack errors\n\n"
        "Frozen SigLIP and DINO view descriptors were normalized per view, averaged, normalized per encoder, then equally concatenated. "
        "Each object receives ten nearest training neighbors outside its original outer fold. This is a descriptive audit, not a new model score.\n\n"
        + pd.DataFrame(table).query("outer_fold == -1").to_markdown(index=False) + "\n\n"
        + pd.DataFrame(target_stats).to_markdown(index=False) + "\n\n"
        + "Similarity and conflicting labels alone do not prove annotation errors. The review_cases.csv pairs require direct visual inspection.\n")
    print(json.dumps({"status": "completed", "rows": len(ids), "seconds": result["seconds"], "quality_strata": [x for x in table if x["outer_fold"] == -1]}), flush=True)


if __name__ == "__main__":
    main()
