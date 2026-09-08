#!/usr/bin/env python3
"""Resumable label-blind all-row mesh-geometry-v2 extraction with known-cache gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mesh_geometry_v2 import mesh_geometry_v2


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_npz(path: Path, **arrays) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def hash_one(item: str, path: str) -> tuple[str, str]:
    return item, sha256(path)


def extract_one(item: str, path: str, destination: str, columns: list[str], chunk_size: int, max_topology_faces: int) -> dict:
    destination_path = Path(destination)
    if destination_path.exists():
        with np.load(destination_path, allow_pickle=False) as saved:
            return {"item_id": item, "seconds": float(saved["seconds"]), "mesh_sha256": str(saved["mesh_sha256"]), "reused_worker_cache": True}
    started = time.monotonic()
    mesh_sha256 = sha256(path)
    with np.load(path, allow_pickle=False) as mesh:
        row = mesh_geometry_v2(mesh["vertices"], mesh["faces"], chunk_size=chunk_size, max_topology_faces=max_topology_faces)
    values = np.asarray([row.get(column, np.nan) for column in columns], dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError(f"infinite geometry feature: {item}")
    seconds = time.monotonic() - started
    _atomic_npz(destination_path, features=values, mesh_sha256=np.asarray(mesh_sha256), seconds=np.asarray(seconds, dtype=np.float64))
    return {"item_id": item, "seconds": seconds, "mesh_sha256": mesh_sha256, "reused_worker_cache": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = Path(config["output"])
    row_cache = Path(config["row_cache"])
    if (output / "features_all.npz").exists() or (output / "complete.json").exists():
        raise FileExistsError("completed all-row cache already exists")
    for path, expected in config["source_sha256"].items():
        if sha256(path) != expected:
            raise ValueError(f"source hash mismatch: {path}")
    output.mkdir(parents=True, exist_ok=True)
    row_cache.mkdir(parents=True, exist_ok=True)

    train_source = np.load(config["train_id_source"], allow_pickle=False)
    train_ids = train_source["item_id"].astype(str).tolist()
    test_ids = pd.read_csv(config["test_ids"], dtype={"item_id": str})["item_id"].tolist()
    ids = train_ids + test_ids
    if len(train_ids) != 8964 or len(test_ids) != 669 or len(ids) != len(set(ids)):
        raise ValueError("expected unique train8964/test669 authoritative IDs")
    train_paths = {path.stem: path for path in Path(config["train_mesh_root"]).glob("*.npz")}
    test_paths = {path.stem: path for path in Path(config["test_mesh_root"]).glob("*.npz")}
    if set(train_ids) != set(train_paths) or set(test_ids) != set(test_paths):
        raise ValueError("authoritative IDs and raw NPZ sets differ")
    all_paths = {**train_paths, **test_paths}

    known = np.load(config["known_cache"], allow_pickle=False)
    known_ids = known["item_id"].astype(str).tolist()
    columns = known["columns"].astype(str).tolist()
    known_features = np.asarray(known["features"], dtype=np.float64)
    if len(known_ids) != 3074 or set(known_ids) - set(train_ids) or known_features.shape != (3074, 26) or len(columns) != 26:
        raise ValueError("known screen geometry-v2 cache contract mismatch")
    known_index = {item: index for index, item in enumerate(known_ids)}
    # Historical rows.jsonl records features and timings but no per-mesh SHA.
    # A current complete raw manifest is therefore mandatory; exact helper replay
    # of known16 is the available cross-run content gate.

    # Hash every raw input before cache reuse, so the all-row artifact records
    # the exact raw source state used for this extraction.
    started = time.monotonic()
    raw_hashes = {}
    with ProcessPoolExecutor(max_workers=int(config["workers"])) as pool:
        futures = [pool.submit(hash_one, item, str(all_paths[item])) for item in ids]
        for count, future in enumerate(as_completed(futures), 1):
            item, digest = future.result(); raw_hashes[item] = digest
            if count % 32 == 0:
                (output / "hash_progress.json").write_text(json.dumps({"hashed": count, "total": len(ids), "updated_seconds": time.monotonic() - started}) + "\n", encoding="utf-8")
    # This is independent current-input identity evidence from the legacy
    # stat-v1 producer, not a hash recorded by the geometry-screen extraction.
    stat_hashes = pd.read_csv(config["train_stat_manifest"], usecols=["item_id", "mesh_sha256"], dtype={"item_id": str, "mesh_sha256": str}).set_index("item_id")
    if not stat_hashes.index.is_unique or set(stat_hashes.index) != set(train_ids) or stat_hashes["mesh_sha256"].isna().any():
        raise ValueError("train stat-v1 mesh SHA manifest contract mismatch")
    mismatched_train = [item for item in train_ids if raw_hashes[item] != stat_hashes.at[item, "mesh_sha256"]]
    if mismatched_train:
        raise ValueError(f"current raw train meshes differ from stat-v1 manifest: {mismatched_train[:3]}")
    (output / "raw_mesh_manifest.json").write_text(json.dumps({"rows": len(ids), "item_id_to_sha256": {item: raw_hashes[item] for item in ids}}, indent=2) + "\n", encoding="utf-8")

    # Recompute first sixteen known inputs before copying the prior cache.
    replay_ids = known_ids[:16]
    replay_records = []
    for item in replay_ids:
        temporary = row_cache / f".replay_{item}.npz"
        record = extract_one(item, str(all_paths[item]), str(temporary), columns, int(config["chunk_size"]), int(config["max_topology_faces"]))
        with np.load(temporary, allow_pickle=False) as replay:
            if not np.array_equal(replay["features"], known_features[known_index[item]], equal_nan=True):
                raise AssertionError(f"known cache replay mismatch: {item}")
        temporary.unlink()
        replay_records.append(record)
    # Copy trusted known rows after raw SHA and helper replay gates.
    for item in known_ids:
        destination = row_cache / f"{item}.npz"
        if not destination.exists():
            _atomic_npz(destination, features=known_features[known_index[item]], mesh_sha256=np.asarray(raw_hashes[item]), seconds=np.asarray(0.0, dtype=np.float64))

    pending = [item for item in ids if item not in known_index]
    records = {record["item_id"]: record for record in replay_records}
    with ProcessPoolExecutor(max_workers=int(config["workers"])) as pool:
        futures = [pool.submit(extract_one, item, str(all_paths[item]), str(row_cache / f"{item}.npz"), columns, int(config["chunk_size"]), int(config["max_topology_faces"])) for item in pending]
        for count, future in enumerate(as_completed(futures), 1):
            record = future.result(); records[record["item_id"]] = record
            if count % 32 == 0:
                completed = {"computed_new": count, "new_total": len(pending), "seconds": time.monotonic() - started}
                (output / "progress.json").write_text(json.dumps(completed) + "\n", encoding="utf-8")

    matrix, timings = [], []
    for item in ids:
        with np.load(row_cache / f"{item}.npz", allow_pickle=False) as row:
            feature = np.asarray(row["features"], dtype=np.float64)
            if feature.shape != (26,) or np.isinf(feature).any() or str(row["mesh_sha256"]) != raw_hashes[item]:
                raise ValueError(f"invalid cached row: {item}")
            matrix.append(feature)
            if item in records:
                timings.append(float(row["seconds"]))
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (9633, 26) or np.isinf(matrix).any():
        raise ValueError("all-cache matrix contract mismatch")
    np.savez_compressed(output / "features_all.npz", item_id=np.asarray(ids), columns=np.asarray(columns), features=matrix, known3074_mask=np.asarray([item in known_index for item in ids], dtype=np.uint8))
    summary = {"status":"PASS","rows":9633,"train_rows":8964,"test_rows":669,"columns":26,"labels_read":False,"known3074_reused":3074,"known16_recomputed_bit_exact":True,"historical_known_raw_sha_comparison":False,"current_train_stat_v1_raw_sha_match":True,"new_rows_computed":len(pending),"seconds":time.monotonic()-started,"computed_seconds_quantiles":dict(zip(["p50","p95","p99"], np.quantile(timings, [.5,.95,.99]).tolist())),"features_sha256":sha256(output / "features_all.npz"),"raw_manifest_sha256":sha256(output / "raw_mesh_manifest.json"),"source_sha256":config["source_sha256"],"runner_sha256":sha256(__file__),"config_sha256":sha256(args.config)}
    (output / "complete.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "progress.json").write_text(json.dumps({"status":"completed", **summary}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
