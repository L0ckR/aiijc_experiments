"""Check the completed CPU point extension without labels or GPU inference."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
REPORT = Path(__file__).resolve().parent
CONFIG_SHA = "b5a1abd9725691719181ad3ffe01aa35338cad592144b414ee8336e3c8b86112"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    config_path = REPORT / "config.json"
    assert sha(config_path) == CONFIG_SHA
    config = json.loads(config_path.read_text())
    output = Path(config["output"])
    result = json.loads((REPORT / "results.json").read_text())
    assert result == json.loads((output / "complete.json").read_text())
    assert result["status"] == "completed" and result["complete"] is True
    progress = json.loads((REPORT / "progress.json").read_text())
    proc = Path("/proc") / str(progress["pid"]) / "cmdline"
    if proc.exists() and b"extend_pointnext_points_r01.py" in proc.read_bytes():
        raise RuntimeError("Producer still running")
    assert result["config_sha256"] == CONFIG_SHA
    for path, expected in config["input_sha256"].items():
        assert sha(ROOT / path) == expected, path
    assert result["input_sha256"] == config["input_sha256"]
    assert result["source_sha256"] == sha(ROOT / "scripts/extend_pointnext_points_r01.py")
    assert result["sampler_sha256"] == sha(ROOT / "src/single19_openshape_gate.py")
    assert result["gpu_initialized"] is False and result["label_columns_read"] is False
    assert result["known16_exact"] is True
    old = json.loads((ROOT / config["old_complete"]).read_text())
    all_ids = pd.read_csv(ROOT / config["canonical_train"], usecols=["item_id"], dtype=str).item_id.tolist()
    known = set(old["ids"])
    ids = [item for item in all_ids if item not in known]
    assert len(all_ids) == len(set(all_ids)) == 8964
    assert len(known) == 3074 and len(ids) == len(set(ids)) == 5890
    assert ids == result["ids"] == config["target_ids"]
    points = np.load(output / "points.npy", mmap_mode="r", allow_pickle=False)
    assert points.shape == (5890, 6, 10000) and points.dtype == np.float32
    assert result["shape"] == list(points.shape) and result["dtype"] == str(points.dtype)
    assert result["points_sha256"] == sha(output / "points.npy")
    assert result["points_bytes"] == (output / "points.npy").stat().st_size
    row_hashes = {}
    centroid_max = 0.0
    radius_error_max = 0.0
    for index, item in enumerate(ids):
        row = np.asarray(points[index])
        assert np.isfinite(row).all()
        assert np.all(row[3:] == np.float32(0.4))
        xyz = row[:3].astype(np.float64)
        centroid_max = max(centroid_max, float(np.abs(xyz.mean(axis=1)).max()))
        radius_error_max = max(radius_error_max, abs(float(np.linalg.norm(xyz, axis=0).max()) - 1.0))
        row_hashes[item] = hashlib.sha256(row.tobytes()).hexdigest()
    assert centroid_max <= 1e-5 and radius_error_max <= 1e-5
    assert row_hashes == result["point_row_sha256"]
    resource = json.loads((ROOT / config["resource_results"]).read_text())
    resource_config = json.loads((ROOT / "experiments/dino/reports/20260910_pointnext_extended_points_resource_r01/config.json").read_text())
    assert resource["status"] == "completed" and resource["config_sha256"] == config["resource_config_sha256"]
    resource_points = np.load(Path(resource_config["output"]) / "points.npy", allow_pickle=False)
    assert ids[:16] == resource["ids"] and np.array_equal(points[:16], resource_points)
    known_replay = json.loads((REPORT / "known16_replay.json").read_text())
    assert known_replay["exact"] is True
    assert [row["item_id"] for row in known_replay["rows"]] == old["ids"][:16]
    assert all(row["sha256"] == old["point_row_sha256"][row["item_id"]] for row in known_replay["rows"])
    mesh_manifest = json.loads((ROOT / config["mesh_manifest"]).read_text())
    assert result["npz_sha256"] == {item: mesh_manifest[item]["sha256"] for item in ids}
    audit = {
        "status": "passed", "rows": 5890, "ordered_unique_ids": True,
        "whole_file_and_all_row_hashes_exact": True, "new16_resource_replay_exact": True,
        "known16_original_replay_metadata_exact": True,
        "centroid_maxabs": centroid_max, "unit_radius_maxabs_error": radius_error_max,
        "constant_rgb_exact": True, "source_sha256": sha(__file__),
        "producer_complete_sha256": sha(output / "complete.json"),
        "scope": "CPU artifact integrity and geometric invariants. No independent resampling of all5890 meshes; producer checked each mesh SHA before and after sampling. No labels or GPU.",
    }
    (REPORT / "independent_artifact_check.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
