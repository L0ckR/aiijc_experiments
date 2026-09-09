"""Resource-only own-sphere component rendering, paired with frozen r02 views.

Whole-object images use the r02 global sphere path and must be byte-identical.
Each selected component/overflow group is additionally rendered after compacting
to its referenced vertices and applying its own sphere fit.  Relation metadata
from the original decomposition is retained without rescaling.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from src.component_relations_geometry import decompose, labels_for
from src.native_normal_raster import PreparedMesh, prepare_mesh, render_prepared
from scripts.render_twelve_view_probe import directions, shade


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def render(mesh, cameras, size):
    images, masks = [], []
    for basis in cameras:
        flat, _, mask = render_prepared(mesh, basis, size)
        if not np.isfinite(flat).all():
            raise ValueError("Nonfinite raster")
        images.append(shade(flat, mask)); masks.append(mask)
    return np.stack(images), np.stack(masks)


def positive_area_mask(vertices, faces):
    """Return the r02-compatible nonzero-area mask after global bbox scaling."""
    center = (vertices.min(0) + vertices.max(0)) / 2
    diagonal = np.linalg.norm(vertices.max(0) - vertices.min(0))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Degenerate welded extent")
    normalized = (vertices - center) / diagonal
    triangles = normalized[faces]
    return np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) > 0


def compact_group(vertices, faces):
    referenced, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    compact_faces = inverse.reshape(faces.shape).astype(np.int64, copy=False)
    if len(referenced) == 0 or compact_faces.min() < 0 or compact_faces.max() >= len(referenced):
        raise ValueError("Invalid compact component geometry")
    return vertices[referenced], compact_faces, referenced


def one(task):
    item, cfg = task
    tick = time.monotonic()
    mesh_path = Path(cfg["mesh_root"]) / f"{item}.npz"
    if sha(mesh_path) != cfg["input_sha256"][str(mesh_path)]:
        raise ValueError("Mesh pin mismatch: " + item)
    with np.load(mesh_path, allow_pickle=False) as value:
        vertices, original_faces = value["vertices"], value["faces"]
    meta, arrays = decompose(vertices, original_faces)
    with np.load(Path(cfg["decomposition"]) / f"{item}.npz", allow_pickle=False) as saved:
        for key in arrays:
            if not np.array_equal(arrays[key], saved[key]):
                raise AssertionError("r01 decomposition replay differs: " + item + ":" + key)
    welded, inverse = np.unique(vertices.astype(np.float64), axis=0, return_inverse=True)
    welded_faces = inverse[original_faces]
    valid = positive_area_mask(welded, welded_faces)
    canonical_faces = np.sort(welded_faces[valid], axis=1)
    canonical_faces = canonical_faces[np.lexsort(canonical_faces.T[::-1])]
    labels = labels_for(len(welded), canonical_faces)
    classes, _ = np.unique(labels[canonical_faces[:, 0]], return_inverse=True)
    oriented = welded_faces[valid]
    owner = np.searchsorted(classes, labels[oriented[:, 0]])
    ranked = arrays["ranked_component_indices"]
    groups = [np.asarray([index]) for index in ranked[:8]]
    if len(ranked) > 8:
        groups.append(np.asarray(ranked[8:]))
    cameras = directions()[:6]
    whole = prepare_mesh(welded, oriented, "sphere", 1.05)
    whole_images, whole_masks = render(whole, cameras, cfg["size"])
    with np.load(Path(cfg["r02_output"]) / f"{item}.npz", allow_pickle=False) as old:
        old_images, old_masks = old["images"].copy(), old["masks"].copy()
    if not np.array_equal(whole_images, old_images[0]) or not np.array_equal(whole_masks, old_masks[0]):
        raise AssertionError("Whole r03 render must exactly replay r02: " + item)
    global_images, global_masks, own_images, own_masks = [], [], [], []
    group_faces, own_referenced, own_vertices, global_occ, own_occ = [], [], [], [], []
    for group in groups:
        take = np.isin(owner, group)
        faces = oriented[take]
        # The frozen r02 group branch uses global vertices/normals unchanged.
        global_part = PreparedMesh(whole.vertices, np.ascontiguousarray(faces),
                                   np.ascontiguousarray(whole.area_normals[take]), whole.vertex_normals)
        gi, gm = render(global_part, cameras, cfg["size"])
        own_v, own_f, referenced = compact_group(welded, faces)
        own_part = prepare_mesh(own_v, own_f, "sphere", 1.05)
        oi, om = render(own_part, cameras, cfg["size"])
        global_images.append(gi); global_masks.append(gm); own_images.append(oi); own_masks.append(om)
        group_faces.append(int(take.sum())); own_referenced.append(int(len(referenced))); own_vertices.append(int(len(own_v)))
        global_occ.append(gm.mean((1, 2)).tolist()); own_occ.append(om.mean((1, 2)).tolist())
    if sum(group_faces) != len(oriented):
        raise AssertionError("All valid faces must be in exactly one group")
    global_images, global_masks = np.stack(global_images), np.stack(global_masks)
    if not np.array_equal(global_images, old_images[1:]) or not np.array_equal(global_masks, old_masks[1:]):
        raise AssertionError("All global component renders must exactly replay r02: " + item)
    output = Path(cfg["output"]) / f"{item}.npz"
    np.savez_compressed(output, item_id=np.asarray(item), whole_images=whole_images, whole_masks=whole_masks,
                        global_group_images=global_images, global_group_masks=global_masks,
                        own_sphere_group_images=np.stack(own_images), own_sphere_group_masks=np.stack(own_masks),
                        slot_centroid=arrays["slot_centroid"], slot_area_fraction=arrays["slot_area_fraction"],
                        slot_size=arrays["slot_size"], slot_valid=arrays["slot_valid"], camera_matrices=np.asarray(cameras),
                        group_face_counts=np.asarray(group_faces), own_referenced_vertex_counts=np.asarray(own_referenced),
                        own_vertex_counts=np.asarray(own_vertices))
    return {"item_id": item, "seconds": time.monotonic() - tick, "groups": len(groups), "group_faces": group_faces,
            "all_valid_faces_accounted": True, "zero_area_faces_excluded": meta["zero_area_faces"],
            "original_relation_metadata_preserved": True, "whole_r02_byte_exact": True,
            "global_occupancy": global_occ, "own_sphere_occupancy": own_occ,
            "global_empty_views": int((np.asarray(global_occ) == 0).sum()),
            "own_sphere_empty_views": int((np.asarray(own_occ) == 0).sum()),
            "own_referenced_vertex_counts": own_referenced, "own_vertex_counts": own_vertices,
            "artifact_sha256": sha(output), "peak_worker_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def main(cfg):
    required = {"scripts/probe_component_visuals_r03.py", "src/component_relations_geometry.py", "src/native_normal_raster.py",
                "src/native_normal_raster.cpp", "scripts/render_twelve_view_probe.py", "src/normal_shading.py",
                cfg["r02_results"], cfg["r02_config"]}
    required.update(str(Path(cfg["mesh_root"]) / f"{item}.npz") for item in cfg["sample_ids"])
    required.update(str(Path(cfg["decomposition"]) / f"{item}.npz") for item in cfg["sample_ids"])
    required.update(str(Path(cfg["r02_output"]) / f"{item}.npz") for item in cfg["sample_ids"])
    if not required.issubset(cfg["input_sha256"]):
        raise ValueError("Missing required source/mesh pins")
    for path, expected in cfg["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError("Pin changed: " + path)
    if cfg["size"] != 224 or cfg["workers"] != 2 or len(cfg["sample_ids"]) != 16:
        raise ValueError("Fixed resource16 rendering contract")
    out = Path(cfg["output"])
    if out.exists():
        raise FileExistsError("Fresh resource output required")
    out.mkdir(parents=True)
    started = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        records = list(pool.map(one, [(item, cfg) for item in cfg["sample_ids"]], chunksize=1))
    result = {"status": "completed", "rows": len(records), "labels_read": False, "gpu_used": False,
              "seconds": time.monotonic() - started, "records": records, "input_sha256": cfg["input_sha256"],
              "source_sha256": sha(__file__), "protocol": "Whole replay r02 exact; own-sphere groups only add local framing; original relation metadata/face ownership retained."}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    main(json.loads(parser.parse_args().config.read_text()))
