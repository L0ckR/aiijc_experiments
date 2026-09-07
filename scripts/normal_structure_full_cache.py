"""Resumable label-free cache of the fixed normal_structure 66-feature schema."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.normal_structure_diagnostic import object_features


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def feature_names_from_probe(image_path):
    values = object_features(image_path)
    names = np.array(list(values), dtype=str)
    assert len(names) == 66 and len(set(names)) == 66
    return names, np.array([values[name] for name in names], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark-count", type=int, default=0)
    args = parser.parse_args()
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    out = Path(cfg["output"])
    chunks = out / "chunks"
    image_dir = Path(cfg["image_directory"])

    source_path = Path(cfg["feature_source"])
    schema_path = Path(cfg["schema_source"])
    assert sha(source_path) == cfg["feature_source_sha256"]
    assert sha(schema_path) == cfg["schema_source_sha256"]
    # Label-free input contract: pandas parses only item_id from the CSV.
    ids = pd.read_csv(cfg["id_csv"], usecols=["item_id"], dtype={"item_id": str}).item_id.to_numpy(str)
    assert len(ids) == cfg["expected_rows"] == 8964 and len(set(ids)) == len(ids)
    assert all((image_dir / f"{item}.png").is_file() for item in ids)

    if args.benchmark_count:
        assert 1 <= args.benchmark_count <= len(ids)
        started = time.monotonic()
        schema, _ = feature_names_from_probe(image_dir / f"{ids[0]}.png")
        for item in ids[1:args.benchmark_count]:
            values = object_features(image_dir / f"{item}.png")
            assert list(values) == schema.tolist() and np.isfinite(list(values.values())).all()
        elapsed = time.monotonic() - started
        atomic_json(out / "benchmark.json", {
            "rows": args.benchmark_count, "seconds": elapsed,
            "seconds_per_png": elapsed / args.benchmark_count,
            "projected_seconds_8964": elapsed / args.benchmark_count * 8964,
            "feature_count": len(schema), "views_per_png": 6,
            "feature_source_sha256": sha(source_path), "schema_source_sha256": sha(schema_path),
        })
        print(json.dumps(json.loads((out / "benchmark.json").read_text()), indent=2))
        return

    lock_stream = (out / "run.lock").open("a+")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("another extractor owns run.lock") from exc
    assert not (out / "results.json").exists(), "completed cache is immutable"
    chunks.mkdir(exist_ok=True)
    started = time.time()
    schema, _ = feature_names_from_probe(image_dir / f"{ids[0]}.png")
    existing = {}
    for path in sorted(chunks.glob("chunk_*.npz")):
        archive = np.load(path, allow_pickle=False)
        assert np.array_equal(archive["feature_names"].astype(str), schema)
        for index, item, values, image_hash in zip(archive["index"], archive["item_id"], archive["features"], archive["image_sha256"]):
            index = int(index); item = str(item)
            assert 0 <= index < len(ids) and ids[index] == item and index not in existing
            assert values.shape == (66,) and np.isfinite(values).all() and len(str(image_hash)) == 64
            existing[index] = (values.astype(np.float64), str(image_hash))
    resume_rows = len(existing)
    atomic_json(out / "status.json", {
        "state": "running", "pid": os.getpid(), "started_unix": started,
        "completed_rows": resume_rows, "expected_rows": len(ids), "resumed_rows": resume_rows,
        "last_item_id": ids[max(existing)] if existing else None,
        "feature_source_sha256": sha(source_path), "schema_source_sha256": sha(schema_path),
        "gpu": False, "threads": 2,
    })

    pending_index, pending_ids, pending_features, pending_hashes = [], [], [], []
    next_chunk = max([int(p.stem.split("_")[-1]) for p in chunks.glob("chunk_*.npz")], default=-1) + 1
    for index, item in enumerate(ids):
        if index in existing:
            continue
        path = image_dir / f"{item}.png"
        # object_features calls the pinned six_views implementation, which asserts six crops.
        values = object_features(path)
        assert list(values) == schema.tolist()
        vector = np.array([values[name] for name in schema], dtype=np.float64)
        assert vector.shape == (66,) and np.isfinite(vector).all()
        pending_index.append(index); pending_ids.append(item); pending_features.append(vector); pending_hashes.append(sha(path))
        if len(pending_index) == cfg["chunk_rows"] or index == len(ids) - 1:
            chunk_path = chunks / f"chunk_{next_chunk:04d}.npz"
            atomic_npz(chunk_path, index=np.array(pending_index, dtype=np.int32),
                       item_id=np.array(pending_ids, dtype=str), features=np.stack(pending_features),
                       feature_names=schema, image_sha256=np.array(pending_hashes, dtype=str))
            for i, item_id, vector_value, image_hash in zip(pending_index, pending_ids, pending_features, pending_hashes):
                existing[i] = (vector_value, image_hash)
            next_chunk += 1
            atomic_json(out / "status.json", {
                "state": "running", "pid": os.getpid(), "started_unix": started,
                "updated_unix": time.time(), "completed_rows": len(existing),
                "expected_rows": len(ids), "resumed_rows": resume_rows,
                "last_item_id": item, "last_chunk": str(chunk_path),
                "feature_source_sha256": sha(source_path), "schema_source_sha256": sha(schema_path),
                "gpu": False, "threads": 2,
            })
            print(f"completed_rows={len(existing)}/{len(ids)}", flush=True)
            pending_index, pending_ids, pending_features, pending_hashes = [], [], [], []

    assert len(existing) == len(ids) and set(existing) == set(range(len(ids)))
    matrix = np.stack([existing[i][0] for i in range(len(ids))])
    hashes = [existing[i][1] for i in range(len(ids))]
    assert matrix.shape == (8964, 66) and np.isfinite(matrix).all()
    feature_path = out / "features.npz"
    atomic_npz(feature_path, item_id=ids, features=matrix, feature_names=schema)
    ordered_hash = hashlib.sha256("\n".join(f"{item}:{image_hash}" for item, image_hash in zip(ids, hashes)).encode()).hexdigest()
    results = {
        "run_id": cfg["run_id"], "status": "complete", "rows": len(ids),
        "shape": list(matrix.shape), "views_per_object": 6,
        "label_free": True, "id_csv_columns_read": ["item_id"],
        "feature_names": schema.tolist(), "finite": bool(np.isfinite(matrix).all()),
        "resumed_rows": resume_rows, "chunk_count": len(list(chunks.glob("chunk_*.npz"))),
        "seconds_this_process": time.time() - started,
        "source_sha256": {
            cfg["id_csv"]: sha(cfg["id_csv"]), str(source_path): sha(source_path),
            str(schema_path): sha(schema_path), str(cfg_path): sha(cfg_path), str(Path(__file__)): sha(__file__),
            "ordered_8964_png_manifest": ordered_hash,
        },
        "features_sha256": sha(feature_path),
        "note": "Full deterministic cache only; no labels, model fitting, calibration, feature selection, or score evaluation.",
    }
    atomic_json(out / "results.json", results)
    atomic_json(out / "status.json", {
        "state": "completed", "pid": os.getpid(), "started_unix": started,
        "completed_unix": time.time(), "completed_rows": len(ids), "expected_rows": len(ids),
        "features_sha256": results["features_sha256"], "gpu": False, "threads": 2,
    })
    print(json.dumps({"status": "complete", "shape": list(matrix.shape),
                      "features_sha256": results["features_sha256"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
