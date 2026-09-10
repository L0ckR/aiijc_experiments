"""Label-free fixed 3074-mesh depth-summary cache; no classifier execution."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import multiprocessing as mp
from pathlib import Path
import platform
import resource
import time

import numpy as np

from src.flat_smooth_raster import canonical_bases
from src.layered_depth_features_r01 import FEATURE_NAMES, summarize_view
from src.native_normal_raster import prepare_mesh
from src import native_layered_depth as raster


SOURCE_FILES = [
    "scripts/cache_layered_depth48_r01.py", "src/layered_depth_features_r01.py",
    "src/native_layered_depth.py", "src/native_layered_depth.cpp",
    "src/native_normal_raster.py", "src/flat_smooth_raster.py",
    "tests/test_layered_depth_features_r01.py",
]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def worker(item):
    start = time.perf_counter()
    path = Path("data/AIC_data/train") / f"{item}.npz"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        vertices, faces = z["vertices"], z["faces"]
    del raw
    mesh = prepare_mesh(vertices, faces, normalization="sphere", margin=1.05)
    summaries, counts = [], []
    for basis in canonical_bases():
        first, second, m1, m2 = raster.render_prepared(mesh, basis, size=256, epsilon=1e-5)
        summaries.append(summarize_view(first, second, m1, m2, epsilon=1e-5))
        counts.append([int(m1.sum()), int(m2.sum())])
    feature = np.concatenate(summaries)
    assert feature.shape == (48,) and np.isfinite(feature).all()
    assert sha(path) == digest, f"Raw mesh changed during extraction: {item}"
    return {"item_id": item, "feature": feature.tolist(), "pixel_counts": counts,
            "source": str(path), "source_sha256": digest, "vertices": len(vertices), "faces": len(faces),
            "seconds": time.perf_counter() - start,
            "worker_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def check(cfg):
    assert cfg["recipe"] == {"size": 256, "epsilon": 1e-5, "normalization": "sphere", "margin": 1.05, "views": 6, "workers": 4}
    assert cfg["ids_source"] == "data/intersection_screen/features.npz"
    assert cfg["feature_names"] == list(FEATURE_NAMES)
    assert set(cfg["input_sha256"]) == set(SOURCE_FILES + [cfg["ids_source"]])
    for p, digest in cfg["input_sha256"].items():
        assert sha(p) == digest, f"Input drift: {p}"
    with np.load(cfg["ids_source"], allow_pickle=False) as z:
        ids = z["ids"].astype(str).tolist()
    assert len(ids) == len(set(ids)) == 3074
    assert all(len(item) == 36 and "/" not in item and "\\" not in item for item in ids)
    assert all((Path("data/AIC_data/train") / f"{item}.npz").is_file() for item in ids)
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    cfg = json.loads(config_bytes)
    ids = check(cfg)
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    # Compile/verify once before spawned workers start; avoid concurrent builds.
    library = Path(raster._library()._name)
    library_sha = sha(library)
    rows = []
    with (output / "rows.jsonl").open("x") as stream, ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        for row in pool.map(worker, ids, chunksize=1):
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if len(rows) % 100 == 0 or len(rows) == len(ids):
                progress = {"completed": len(rows), "expected": len(ids), "seconds": time.perf_counter()-start,
                            "last_item_id": row["item_id"], "last_faces": row["faces"]}
                dump(output / "progress.json", progress)
                print(json.dumps(progress), flush=True)
    assert [row["item_id"] for row in rows] == ids
    features = np.asarray([row["feature"] for row in rows], dtype=np.float64)
    counts = np.asarray([row["pixel_counts"] for row in rows], dtype=np.int32)
    assert features.shape == (3074, 48) and np.isfinite(features).all()
    assert counts.shape == (3074, 6, 2)
    cache = output / "features.npz"
    np.savez_compressed(cache, ids=np.asarray(ids), features=features,
                        feature_names=np.asarray(FEATURE_NAMES), pixel_counts=counts)
    assert check(cfg) == ids and sha(args.config) == config_sha
    assert sha(library) == library_sha
    result = {"status": "completed", "count": len(rows), "shape": list(features.shape),
              "started_at": started, "completed_at": datetime.now(timezone.utc).isoformat(),
              "config_sha256": config_sha, "input_sha256": cfg["input_sha256"],
              "cache": str(cache), "cache_sha256": sha(cache), "rows": str(output/"rows.jsonl"), "rows_sha256": sha(output/"rows.jsonl"),
              "binary": str(library), "binary_sha256": library_sha, "seconds": time.perf_counter()-start,
              "maximum_worker_rss_bytes": max(row["worker_max_rss_bytes"] for row in rows),
              "maximum_faces": max(row["faces"] for row in rows),
              "python": platform.python_version(), "numpy": np.__version__,
              "scope": "Label-free raw geometry summaries only. Mesh bytes used are hashed before parsing and rechecked after that item; full source/config pins checked at end. No classifier or task score."}
    dump(output / "results.json", result)
    print(json.dumps({k:result[k] for k in ["status", "count", "seconds", "maximum_worker_rss_bytes", "maximum_faces"]}), flush=True)


if __name__ == "__main__":
    main()
