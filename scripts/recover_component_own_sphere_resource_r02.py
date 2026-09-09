"""Validate the completed r01 workers after its final aggregation-only failure."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_item(root, item, expected_mesh_hash):
    record_path, artifact_path = root / "records" / f"{item}.json", root / "items" / f"{item}.npz"
    record = json.loads(record_path.read_text())
    if record.get("item_id") != item or record.get("mesh_sha256") != expected_mesh_hash or record.get("failure") is not None:
        raise ValueError("Unexpected resource record: " + item)
    if sha(artifact_path) != record.get("artifact_sha256"):
        raise ValueError("Artifact hash mismatch: " + item)
    with np.load(artifact_path, allow_pickle=False) as value:
        required = {"item_id", "camera_matrices", "whole_gray", "whole_mask", "group_gray", "group_mask", "group_available",
                    "group_visible", "slot_centroid", "slot_size", "slot_area_fraction", "slot_valid", "group_face_counts",
                    "group_referenced_vertices", "object_available"}
        if not required.issubset(value.files) or value["item_id"].item() != item:
            raise ValueError("Artifact schema/ID mismatch: " + item)
        if (value["whole_gray"].shape != (6, 224, 224) or value["group_gray"].shape != (9, 6, 224, 224)
                or value["whole_mask"].shape != (6, 224, 224) or value["group_mask"].shape != (9, 6, 224, 224)
                or value["group_available"].shape != (9,) or value["group_visible"].shape != (9, 6)
                or value["slot_centroid"].shape != (9, 3) or value["slot_size"].shape != (9, 3)
                or value["slot_area_fraction"].shape != (9,) or value["group_face_counts"].shape != (9,)):
            raise ValueError("Artifact dimensional schema mismatch: " + item)
        numeric = [value[name] for name in ("slot_centroid", "slot_size", "slot_area_fraction")]
        if not all(np.isfinite(array).all() for array in numeric) or value["object_available"].item() != 1:
            raise ValueError("Artifact finite/availability mismatch: " + item)
        if not np.isin(value["whole_mask"], [0, 1]).all() or not np.isin(value["group_mask"], [0, 1]).all():
            raise ValueError("Artifact mask values mismatch: " + item)
    return record


def main(cfg):
    for path, expected in cfg["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError("Pinned input changed: " + path)
    source = Path(cfg["failed_output"])
    failure = json.loads((source / "failure.json").read_text())
    if failure.get("error_type") != "AttributeError" or "NoneType" not in failure.get("error", ""):
        raise ValueError("Not the recorded aggregation-only failure")
    records = [validate_item(source, item, cfg["mesh_sha256"][item]) for item in cfg["ids"]]
    result = {"status": "completed_recovery", "rows": len(records), "rerendered": False, "unexpected_failures": 0,
              "records": records, "measured_seconds": {row["item_id"]: row["seconds"] for row in records},
              "peak_worker_rss_mib": {row["item_id"]: row["peak_worker_rss_mib"] for row in records},
              "failure_interpretation": "r01 worker artifacts valid; only null-unsafe terminal aggregation failed",
              "input_sha256": cfg["input_sha256"], "source_sha256": sha(__file__)}
    output = Path(cfg["output"]); output.mkdir(parents=True, exist_ok=False)
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    main(json.loads(parser.parse_args().config.read_text()))
