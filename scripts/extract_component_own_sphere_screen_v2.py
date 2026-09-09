"""Label-blind component-view cache using the r03 own-sphere framing contract."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.component_relations_geometry import decompose, labels_for
from src.native_normal_raster import prepare_mesh, render_prepared
from scripts.probe_component_visuals_r03 import compact_group, positive_area_mask
from scripts.render_twelve_view_probe import directions, shade


class InputPinError(RuntimeError):
    pass


class UnavailableGeometryError(ValueError):
    """Only explicit empty/zero-positive-area inputs may receive zero payloads."""
    pass


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gray_views(mesh, cameras, size):
    images, masks = [], []
    for basis in cameras:
        flat, _, mask = render_prepared(mesh, basis, size)
        rgb = np.asarray(shade(flat, mask), dtype=np.uint8)
        if rgb.shape != (size, size, 3) or not np.array_equal(rgb[..., 0], rgb[..., 1]) or not np.array_equal(rgb[..., 1], rgb[..., 2]):
            raise ValueError("NormalShading must produce grayscale RGB")
        images.append(rgb[..., 0]); masks.append(mask.astype(np.uint8))
    return np.stack(images), np.stack(masks)


def empty_payload(size):
    return {"whole_gray": np.zeros((6, size, size), np.uint8), "whole_mask": np.zeros((6, size, size), np.uint8),
            "group_gray": np.zeros((9, 6, size, size), np.uint8), "group_mask": np.zeros((9, 6, size, size), np.uint8),
            "group_available": np.zeros(9, np.uint8), "group_visible": np.zeros((9, 6), np.uint8),
            "slot_centroid": np.zeros((9, 3), np.float64), "slot_size": np.zeros((9, 3), np.float64),
            "slot_area_fraction": np.zeros(9, np.float64), "slot_valid": np.zeros(9, np.uint8),
            "group_face_counts": np.zeros(9, np.int64), "group_referenced_vertices": np.zeros(9, np.int64),
            "object_available": np.asarray(0, np.uint8)}


def r03_payload(item, cfg, expected_mesh_hash):
    """Convert an exact r03 archive to the lean fixed-width production schema."""
    source = Path(cfg["r03_output"]) / f"{item}.npz"
    expected = cfg["r03_artifact_sha256"][item]
    if sha(source) != expected:
        raise InputPinError("r03 artifact changed: " + item)
    with np.load(source, allow_pickle=False) as value:
        required = {"item_id", "whole_images", "whole_masks", "own_sphere_group_images", "own_sphere_group_masks",
                    "slot_centroid", "slot_size", "slot_area_fraction", "slot_valid", "group_face_counts",
                    "own_referenced_vertex_counts", "camera_matrices"}
        if not required.issubset(value.files) or value["item_id"].item() != item:
            raise ValueError("r03 schema/ID mismatch: " + item)
        whole, whole_mask = value["whole_images"], value["whole_masks"]
        groups, group_mask = value["own_sphere_group_images"], value["own_sphere_group_masks"]
        if (whole.shape != (6, cfg["size"], cfg["size"], 3) or whole_mask.shape != whole.shape[:-1]
                or groups.ndim != 5 or groups.shape[1:] != whole.shape or group_mask.shape != groups.shape[:-1]
                or len(groups) > 9 or not np.array_equal(value["camera_matrices"], np.asarray(directions()[:6]))):
            raise ValueError("r03 image/camera schema mismatch: " + item)
        if not np.array_equal(whole[..., 0], whole[..., 1]) or not np.array_equal(whole[..., 1], whole[..., 2]) or not np.array_equal(groups[..., 0], groups[..., 1]) or not np.array_equal(groups[..., 1], groups[..., 2]):
            raise ValueError("r03 source is not grayscale: " + item)
        payload = empty_payload(cfg["size"])
        payload.update({"whole_gray": whole[..., 0], "whole_mask": whole_mask.astype(np.uint8),
                        "group_gray": payload["group_gray"], "group_mask": payload["group_mask"],
                        "slot_centroid": value["slot_centroid"].copy(), "slot_size": value["slot_size"].copy(),
                        "slot_area_fraction": value["slot_area_fraction"].copy(), "slot_valid": value["slot_valid"].astype(np.uint8),
                        "group_face_counts": np.pad(value["group_face_counts"], (0, 9-len(groups))),
                        "group_referenced_vertices": np.pad(value["own_referenced_vertex_counts"], (0, 9-len(groups))),
                        "object_available": np.asarray(1, np.uint8)})
        payload["group_gray"][:len(groups)] = groups[..., 0]
        payload["group_mask"][:len(groups)] = group_mask.astype(np.uint8)
        payload["group_available"][:len(groups)] = 1
        payload["group_visible"][:len(groups)] = group_mask.any((2, 3)).astype(np.uint8)
    return payload, {"reused_r03_exact": True, "mesh_sha256": expected_mesh_hash, "groups": int(len(groups)), "failure": None}


def validate_geometry_or_unavailable(vertices, faces):
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Unexpected vertex/face schema")
    if not len(vertices) or not len(faces):
        raise UnavailableGeometryError("Empty vertices or faces")
    if not np.isfinite(vertices).all() or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Unexpected nonfinite/out-of-range geometry")
    welded, inverse = np.unique(vertices.astype(np.float64), axis=0, return_inverse=True)
    if len(welded) < 3:
        raise UnavailableGeometryError("Fewer than three unique vertices")
    welded_faces = inverse[faces]
    try:
        positive = positive_area_mask(welded, welded_faces)
    except ValueError as error:
        raise UnavailableGeometryError("Zero-extent geometry") from error
    if not positive.any():
        raise UnavailableGeometryError("No positive-area faces")
    return welded, welded_faces, positive


def render_payload(vertices, faces, cfg):
    welded, welded_faces, valid = validate_geometry_or_unavailable(vertices, faces)
    meta, arrays = decompose(vertices, faces)
    oriented = welded_faces[valid]
    canonical = np.sort(oriented, axis=1); canonical = canonical[np.lexsort(canonical.T[::-1])]
    labels = labels_for(len(welded), canonical)
    classes = np.unique(labels[canonical[:, 0]])
    owner = np.searchsorted(classes, labels[oriented[:, 0]])
    ranked = arrays["ranked_component_indices"]
    groups = [np.asarray([index]) for index in ranked[:8]]
    if len(ranked) > 8:
        groups.append(np.asarray(ranked[8:]))
    whole = prepare_mesh(welded, oriented, "sphere", 1.05)
    cameras = directions()[:6]
    payload = empty_payload(cfg["size"])
    payload["whole_gray"], payload["whole_mask"] = gray_views(whole, cameras, cfg["size"])
    payload["slot_centroid"] = arrays["slot_centroid"].copy()
    payload["slot_size"] = arrays["slot_size"].copy()
    payload["slot_area_fraction"] = arrays["slot_area_fraction"].copy()
    payload["slot_valid"] = arrays["slot_valid"].astype(np.uint8)
    payload["object_available"] = np.asarray(1, np.uint8)
    for index, group in enumerate(groups):
        take = np.isin(owner, group); group_faces = oriented[take]
        own_vertices, own_faces, referenced = compact_group(welded, group_faces)
        own = prepare_mesh(own_vertices, own_faces, "sphere", 1.05)
        images, masks = gray_views(own, cameras, cfg["size"])
        payload["group_gray"][index], payload["group_mask"][index] = images, masks
        payload["group_available"][index] = 1; payload["group_visible"][index] = masks.any((1, 2)).astype(np.uint8)
        payload["group_face_counts"][index] = len(group_faces); payload["group_referenced_vertices"][index] = len(referenced)
    if payload["group_face_counts"].sum() != len(oriented):
        raise ValueError("Component groups do not cover all valid faces")
    return payload, {"reused_r03_exact": False, "groups": len(groups), "failure": None,
                     "zero_area_faces_excluded": int((~valid).sum()), "all_valid_faces_accounted": True,
                     "overflow_present": bool(len(ranked) > 8)}


def write_payload(path, item, payload):
    np.savez_compressed(path, item_id=np.asarray(item), camera_matrices=np.asarray(directions()[:6]), **payload)


def one(task):
    item, expected_hash, cfg = task
    tick = time.monotonic(); mesh = Path(cfg["mesh_root"]) / f"{item}.npz"
    actual_hash = sha(mesh)
    if actual_hash != expected_hash:
        raise InputPinError("Mesh bytes changed: " + item)
    try:
        if item in cfg["reuse_r03_ids"]:
            payload, record = r03_payload(item, cfg, actual_hash)
        else:
            with np.load(mesh, allow_pickle=False) as value:
                payload, record = render_payload(value["vertices"], value["faces"], cfg)
            record["mesh_sha256"] = actual_hash
    except InputPinError:
        raise
    except UnavailableGeometryError as error:
        payload = empty_payload(cfg["size"])
        record = {"reused_r03_exact": False, "mesh_sha256": actual_hash, "groups": 0,
                  "failure": {"kind": "explicit_unavailable_geometry", "type": type(error).__name__, "message": str(error)[:240]},
                  "all_valid_faces_accounted": False}
    except Exception as error:
        record = {"item_id": item, "mesh_sha256": actual_hash, "failure": {"kind": "unexpected", "type": type(error).__name__, "message": str(error)[:240]}}
        (Path(cfg["output"]) / "records" / f"{item}.json").write_text(json.dumps(record, indent=2) + "\n")
        raise
    path = Path(cfg["output"]) / "items" / f"{item}.npz"; write_payload(path, item, payload)
    record.update({"item_id": item, "object_available": bool(payload["object_available"]),
                   "group_available": int(payload["group_available"].sum()), "visible_group_views": int(payload["group_visible"].sum()),
                   "artifact_sha256": sha(path), "artifact_bytes": path.stat().st_size,
                   "seconds": time.monotonic() - tick, "peak_worker_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    (Path(cfg["output"]) / "records" / f"{item}.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def unexpected_records(records):
    return [row for row in records if ((row.get("failure") or {}).get("kind") == "unexpected")]


def main(cfg):
    required = {"scripts/extract_component_own_sphere_screen_v2.py", "scripts/probe_component_visuals_r03.py", "src/component_relations_geometry.py",
                "src/native_normal_raster.py", "src/native_normal_raster.cpp", "scripts/render_twelve_view_probe.py", "src/normal_shading.py",
                cfg["manifest"], cfg["mesh_hash_table"], cfg["face_count_table"], cfg["r03_results"]}
    if not required.issubset(cfg["input_sha256"]):
        raise ValueError("Missing required static input pins")
    for path, expected in cfg["input_sha256"].items():
        if sha(path) != expected:
            raise InputPinError("Pinned source/input changed: " + path)
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    manifest_ids = sum((manifest["parts"][part]["ids"] for part in ("train", "calibration", "screen")), [])
    ids = list(cfg["ids"])
    if len(ids) != len(set(ids)) or len(ids) != cfg["expected_rows"] or not set(ids).issubset(set(manifest_ids)):
        raise ValueError("Run IDs must be a unique declared subset of the fixed manifest")
    if cfg["mode"] == "full" and ids != manifest_ids:
        raise ValueError("Full cache must retain exact manifest order")
    if cfg["mode"] == "resource_largest2":
        counts = pd.read_csv(cfg["face_count_table"], dtype={"item_id": str}).set_index("item_id")
        raw_faces = np.rint(np.expm1(counts.loc[manifest_ids, "log_faces"].to_numpy(np.float64))).astype(np.int64)
        expected = [manifest_ids[index] for index in np.argsort(-raw_faces, kind="stable")[:2]]
        if ids != expected:
            raise ValueError("Resource IDs are not the fixed two largest raw-face meshes")
    table = pd.read_csv(cfg["mesh_hash_table"], dtype={"item_id": str}).set_index("item_id")
    if not table.index.is_unique or table.loc[ids, "mesh_sha256"].isna().any():
        raise ValueError("Mesh hash table schema")
    output = Path(cfg["output"])
    if cfg["allow_resume"]:
        raise ValueError("Resume is intentionally unsupported for this fresh cache; use a new registered run after failure")
    if output.exists():
        raise FileExistsError("Fresh output required")
    (output / "items").mkdir(parents=True, exist_ok=True); (output / "records").mkdir(exist_ok=True)
    tasks = [(item, table.at[item, "mesh_sha256"], cfg) for item in ids]
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        for done, record in enumerate(pool.map(one, tasks, chunksize=1), 1):
            if done % 16 == 0 or done == len(tasks):
                print(json.dumps({"status": "running", "new_done": done, "new_total": len(tasks), "last": record["item_id"]}), flush=True)
    records = [json.loads((output / "records" / f"{item}.json").read_text()) for item in ids]
    if len(records) != len(ids) or any(row["item_id"] != item for row, item in zip(records, ids)):
        raise AssertionError("Output ID order/coverage")
    unexpected = unexpected_records(records)
    if unexpected:
        raise AssertionError("Unexpected failures cannot be reported as completed")
    result = {"status": "completed", "rows": len(ids), "labels_read": False, "gpu_used": False, "seconds": time.monotonic() - started,
              "records": records, "input_sha256": cfg["input_sha256"], "source_sha256": sha(__file__),
              "unexpected_failures": 0, "resource_eligible": bool(cfg["mode"] != "resource_largest2" or not unexpected),
              "schema": {"whole_gray": [6, cfg["size"], cfg["size"]], "group_gray": [9, 6, cfg["size"], cfg["size"]], "availability": "object/group/view masks preserve every manifest ID; failed render rows are explicit zero payloads"}}
    (output / "complete.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    config = json.loads(parser.parse_args().config.read_text())
    try:
        main(config)
    except BaseException as error:
        output = Path(config["output"])
        if output.exists():
            (output / "failure.json").write_text(json.dumps({"status": "failed", "error_type": type(error).__name__,
                "error": str(error), "source_sha256": sha(__file__)}, indent=2) + "\n")
        raise
