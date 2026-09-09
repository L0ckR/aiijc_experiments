"""Resource gate for ordered-coordinate canonicalization; reuse existing raw-v2 controls."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from src.stat_features_v2 import mesh_statistics_v2
from canonical_order_r03 import canonical_order


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    out = Path(config["output"])
    if out.exists():
        raise FileExistsError(out)
    for path, expected in config["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError(path)
    with np.load(config["raw_control_vectors"], allow_pickle=False) as source:
        ids, columns = source["item_id"].astype(str).tolist(), source["columns"].astype(str).tolist()
        raw = source["vectors"][:, :2].copy()
    out.mkdir(parents=True)
    records, vectors = [], []
    started = time.monotonic()
    for item in ids:
        with np.load(Path(config["mesh_dir"]) / (item + ".npz"), allow_pickle=False) as mesh:
            vertices, faces = mesh["vertices"], mesh["faces"]
        rng = np.random.default_rng(config["seed"])
        permutation = rng.permutation(len(vertices))
        inverse = np.empty(len(vertices), dtype=int)
        inverse[permutation] = np.arange(len(vertices))
        shuffled_faces = inverse[faces[rng.permutation(len(faces))]]
        v, f = canonical_order(vertices, faces)
        other_v, other_f = canonical_order(vertices[permutation], shuffled_faces)
        if not np.array_equal(v, other_v) or not np.array_equal(v[f], other_v[other_f]):
            (out / "failure.json").write_text(json.dumps({"item_id": item, "reason": "Ordered coordinate geometry mismatch"}))
            raise AssertionError("Canonical geometry mismatch")
        first, second = mesh_statistics_v2(v, f, seed=config["seed"]), mesh_statistics_v2(other_v, other_f, seed=config["seed"])
        if set(first) != set(columns) or set(second) != set(columns):
            raise ValueError("Feature keys changed")
        pair = np.asarray([[entry[name] for name in columns] for entry in [first, second]], dtype=np.float64)
        if not np.isfinite(pair).all():
            raise ValueError("Nonfinite canonical features")
        vectors.append(pair)
        row = {"item_id": item, "coordinate_arrays_equal": True, "feature_arrays_equal": bool(np.array_equal(*pair)),
               "canonical_max_abs": float(np.abs(pair[0] - pair[1]).max())}
        records.append(row)
        (out / "partial_results.json").write_text(json.dumps({"records": records}, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    vectors = np.asarray(vectors)
    np.savez_compressed(out / "vectors.npz", item_id=np.asarray(ids), columns=np.asarray(columns), raw_control=raw, canonical=vectors)
    result = {"status": "completed", "rows": len(ids), "records": records, "seconds": time.monotonic() - started,
              "raw_v2_max_abs": float(np.abs(raw[:, 0] - raw[:, 1]).max()),
              "canonical_v2_max_abs": float(np.abs(vectors[:, 0] - vectors[:, 1]).max()),
              "all_canonical_exact": bool(np.array_equal(vectors[:, 0], vectors[:, 1])),
              "input_sha256": config["input_sha256"], "config_sha256": sha(args.config),
              "limitations": ["No classifier fit or score; 16 fixed large train meshes.",
                              "Invariance is to vertex and face row permutations, not arbitrary rotations/remeshing."]}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
