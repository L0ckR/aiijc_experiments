"""Bounded exact solid-angle winding diagnostic; no mesh repair or training."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generalized_winding_number(vertices: np.ndarray, faces: np.ndarray,
                               queries: np.ndarray, face_chunk: int = 4096) -> np.ndarray:
    """Direct generalized winding number as summed oriented triangle solid angles."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    q = np.asarray(queries, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or q.ndim != 2 or q.shape[1] != 3:
        raise ValueError("vertices and queries must be Nx3")
    if f.ndim != 2 or f.shape[1] != 3 or not np.issubdtype(f.dtype, np.integer):
        raise ValueError("faces must be integer Mx3")
    if not np.isfinite(v).all() or not np.isfinite(q).all():
        raise ValueError("non-finite geometry")
    if np.any(f < 0) or np.any(f >= len(v)):
        raise ValueError("face index out of range")
    winding = np.zeros(len(q), dtype=np.float64)
    for start in range(0, len(f), face_chunk):
        triangles = v[f[start:start + face_chunk]]
        a = triangles[None, :, 0] - q[:, None, :]
        b = triangles[None, :, 1] - q[:, None, :]
        c = triangles[None, :, 2] - q[:, None, :]
        la = np.linalg.norm(a, axis=2); lb = np.linalg.norm(b, axis=2); lc = np.linalg.norm(c, axis=2)
        numerator = np.einsum("qfi,qfi->qf", a, np.cross(b, c))
        denominator = (la * lb * lc + np.einsum("qfi,qfi->qf", a, b) * lc
                       + np.einsum("qfi,qfi->qf", b, c) * la
                       + np.einsum("qfi,qfi->qf", c, a) * lb)
        winding += np.sum(2.0 * np.arctan2(numerator, denominator), axis=1)
    return winding / (4.0 * np.pi)


def fixed_queries(vertices: np.ndarray, grid: int) -> np.ndarray:
    lo = vertices.min(axis=0); extent = vertices.max(axis=0) - lo
    if not np.isfinite(extent).all() or extent.max() <= 0:
        raise ValueError("degenerate bounding box")
    # Cell centers avoid bbox surfaces and make the query set deterministic.
    x = (np.arange(grid, dtype=np.float64) + 0.5) / grid
    unit = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
    return lo + unit * extent


def winding_features(vertices: np.ndarray, faces: np.ndarray, grid: int) -> dict[str, float]:
    values = generalized_winding_number(vertices, faces, fixed_queries(vertices, grid))
    absolute = np.abs(values)
    residual = np.minimum(absolute, np.abs(absolute - 1.0))
    center = generalized_winding_number(vertices, faces, ((vertices.min(0) + vertices.max(0)) / 2)[None])
    return {
        "winding_abs_mean": float(absolute.mean()),
        "winding_abs_q50": float(np.quantile(absolute, .5)),
        "winding_abs_q90": float(np.quantile(absolute, .9)),
        "winding_abs_max": float(absolute.max()),
        "winding_integer_residual_mean": float(residual.mean()),
        "winding_integer_residual_q90": float(np.quantile(residual, .9)),
        "winding_inside_fraction": float((absolute >= .5).mean()),
        "winding_near_unit_fraction": float((np.abs(absolute - 1) <= .1).mean()),
        "winding_center_abs": float(abs(center[0])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg_path = Path(args.config); cfg = json.loads(cfg_path.read_text())
    out = Path(cfg["output_dir"]); result_path = out / "results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    started = time.monotonic()
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    existing = pd.read_csv(cfg["existing_features"], dtype={"item_id": str}).set_index("item_id")
    if not folds.index.is_unique or not labels.index.is_unique or not existing.index.is_unique:
        raise ValueError("duplicate IDs")
    common = labels.index.intersection(folds.index).intersection(existing.index)
    table = pd.DataFrame(index=common)
    table["fold"] = folds.loc[common, "fold"].astype(int)
    table["open"] = labels.loc[common, "OUTPUT:open"].astype(int)
    table["faces_estimate"] = np.rint(np.expm1(existing.loc[common, "log_faces"])).astype(int)
    chosen = []
    for fold in cfg["folds_used"]:
        for value in [0, 1]:
            eligible = table[(table.fold == fold) & (table.open == value)
                             & (table.faces_estimate <= cfg["max_faces"])].sort_index()
            selected = eligible.head(cfg["rows_per_fold_class"])
            if len(selected) != cfg["rows_per_fold_class"]:
                raise ValueError(f"insufficient rows for fold={fold}, open={value}")
            chosen.extend(selected.index.tolist())
    if len(chosen) != len(set(chosen)):
        raise ValueError("selection overlap")

    rows = []
    for item in chosen:
        path = Path(cfg["mesh_dir"]) / f"{item}.npz"
        with np.load(path, allow_pickle=False) as mesh:
            vertices = np.asarray(mesh["vertices"]); faces = np.asarray(mesh["faces"])
        if len(faces) > cfg["max_faces"]:
            raise ValueError(f"face cap exceeded: {item}")
        row = {"item_id": item, "fold": int(table.loc[item, "fold"]),
               "open": int(table.loc[item, "open"]), "vertices": len(vertices),
               "faces": len(faces), "mesh_sha256": sha256(path)}
        row.update(winding_features(vertices, faces, cfg["query_grid"]))
        for name in cfg["existing_comparators"]:
            row[name] = float(existing.loc[item, name])
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values(["fold", "open", "item_id"])
    feature_path = out / "features.csv"; frame.to_csv(feature_path, index=False)

    feature_names = [c for c in frame if c.startswith("winding_")]
    summaries = {}
    for name in feature_names:
        negative = frame.loc[frame.open == 0, name]; positive = frame.loc[frame.open == 1, name]
        auc = roc_auc_score(frame.open, frame[name])
        summaries[name] = {"open0_mean": float(negative.mean()), "open1_mean": float(positive.mean()),
                           "mean_difference": float(positive.mean() - negative.mean()),
                           "rank_auc": float(max(auc, 1 - auc)),
                           "rank_direction": "higher_open" if auc >= .5 else "lower_open"}
    correlations = {
        f"{a}__{b}": float(frame[[a, b]].corr(method="spearman").iloc[0, 1])
        for a in feature_names for b in cfg["existing_comparators"]
    }
    results = {
        "status": "completed_descriptive_probe",
        "method": "direct generalized winding number from oriented triangle solid angles",
        "rows": len(frame), "folds": sorted(frame.fold.unique().tolist()),
        "class_counts": {str(k): int(v) for k, v in frame.open.value_counts().sort_index().items()},
        "selection": "first item_id per fixed fold/class stratum after face cap; labels used only for stratification/evaluation",
        "query_grid": cfg["query_grid"], "queries_per_mesh": cfg["query_grid"] ** 3,
        "max_faces": cfg["max_faces"], "feature_summary": summaries,
        "spearman_vs_existing": correlations,
        "feature_sha256": sha256(feature_path), "config_sha256": sha256(cfg_path),
        "script_sha256": sha256(__file__), "source_sha256": {
            cfg["folds"]: sha256(cfg["folds"]), cfg["labels"]: sha256(cfg["labels"]),
            cfg["existing_features"]: sha256(cfg["existing_features"]),
        },
        "seconds": time.monotonic() - started, "threads": 1, "gpu": False,
        "claim": "Small fixed stratified descriptive probe only; no F1 or generalization claim.",
    }
    result_path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
