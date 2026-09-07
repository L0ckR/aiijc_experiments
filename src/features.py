from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from PIL import Image


def _stats(x: np.ndarray, prefix: str) -> tuple[list[str], list[float]]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    names = [f"{prefix}_{s}" for s in ("mean", "std", "min", "q10", "median", "q90", "max")]
    if not len(x): return names, [0.0] * len(names)
    values = [x.mean(), x.std(), x.min(), *np.quantile(x, [.1, .5, .9]), x.max()]
    return names, [float(v) for v in values]


def extract_mesh_features(npz_path: str) -> dict[str, float]:
    """Robust topology/shape descriptor for valid and malformed meshes."""
    with np.load(npz_path) as data:
        vertices = np.asarray(data["vertices"], dtype=np.float64)
        faces = np.asarray(data["faces"], dtype=np.int64)
    result: dict[str, float] = {
        "log_vertices": float(np.log1p(len(vertices))), "log_faces": float(np.log1p(len(faces))),
        "vertex_nonfinite_ratio": float(1 - np.isfinite(vertices).all(1).mean()) if len(vertices) else 1.0,
    }
    vertices = np.nan_to_num(vertices, nan=0.0, posinf=0.0, neginf=0.0)
    valid_f = (faces >= 0).all(1) & (faces < len(vertices)).all(1) if len(faces) else np.zeros(0, bool)
    result["invalid_face_ratio"] = float(1 - valid_f.mean()) if len(faces) else 1.0
    faces = faces[valid_f]
    if not len(vertices) or not len(faces): return result
    # A few scans contain hundreds of thousands of triangles. Exact edge tables for
    # those meshes dominate preprocessing, while sampled statistics are sufficient
    # for the classifier and deterministic across machines.
    if len(faces) > 120_000:
        sample_idx = np.linspace(0, len(faces) - 1, 120_000, dtype=np.int64)
        faces = faces[sample_idx]
    canonical_faces = np.sort(faces, axis=1)
    result["repeated_vertex_face_ratio"] = float(((canonical_faces[:, 0] == canonical_faces[:, 1]) |
                                                   (canonical_faces[:, 1] == canonical_faces[:, 2])).mean())
    result["duplicate_face_ratio"] = float(1 - len(np.unique(canonical_faces, axis=0)) / len(faces))

    extent = vertices.max(0) - vertices.min(0)
    scale = max(float(extent.max()), 1e-12)
    vn = (vertices - vertices.mean(0)) / scale
    result.update({f"bbox_{axis}": float(extent[i] / scale) for i, axis in enumerate("xyz")})
    result["bbox_volume"] = float(np.prod(extent / scale))
    core_extent = np.quantile(vertices, .95, axis=0) - np.quantile(vertices, .05, axis=0)
    result["core_to_bbox"] = float(np.prod(core_extent / np.maximum(extent, 1e-12)))
    covariance = np.cov(vn, rowvar=False)
    eigenvalues = np.sort(np.maximum(np.linalg.eigvalsh(covariance), 0))[::-1]
    eigenvalues /= max(float(eigenvalues.sum()), 1e-12)
    result.update({f"pca_{i}": float(v) for i, v in enumerate(eigenvalues)})
    result["linearity"] = float((eigenvalues[0] - eigenvalues[1]) / max(eigenvalues[0], 1e-12))
    result["planarity"] = float((eigenvalues[1] - eigenvalues[2]) / max(eigenvalues[0], 1e-12))
    names, values = _stats(np.linalg.norm(vn, axis=1), "vertex_radius"); result.update(zip(names, values))

    tri = vertices[faces]
    vec1, vec2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cross = np.cross(vec1, vec2); double_area = np.linalg.norm(cross, axis=1)
    areas = double_area * .5 / scale**2
    result["surface_area"] = float(areas.sum())
    result["degenerate_face_ratio"] = float((double_area <= scale**2 * 1e-12).mean())
    tetra_volumes = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / (6 * scale**3)
    result["signed_volume_abs"] = float(abs(tetra_volumes.sum()))
    result["absolute_tetra_volume"] = float(np.abs(tetra_volumes).sum())
    result["winding_consistency"] = float(abs(tetra_volumes.sum()) / max(np.abs(tetra_volumes).sum(), 1e-12))
    result["surface_compactness"] = float(areas.sum() / max(abs(tetra_volumes.sum()) ** (2 / 3), 1e-12))
    names, values = _stats(areas, "face_area"); result.update(zip(names, values))

    raw_edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    face_index = np.tile(np.arange(len(faces)), 3)
    edges = np.sort(raw_edges, axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0])); edges, face_index = edges[order], face_index[order]
    unique_edges, first, counts = np.unique(edges, axis=0, return_index=True, return_counts=True)
    result["log_edges"] = float(np.log1p(len(unique_edges)))
    result["boundary_edge_ratio"] = float((counts == 1).mean())
    result["manifold_edge_ratio"] = float((counts == 2).mean())
    result["nonmanifold_edge_ratio"] = float((counts > 2).mean())
    result["euler_over_faces"] = float((len(vertices) - len(unique_edges) + len(faces)) / max(len(faces), 1))
    edge_lengths = np.linalg.norm(vertices[unique_edges[:, 0]] - vertices[unique_edges[:, 1]], axis=1) / scale
    names, values = _stats(edge_lengths, "edge_length"); result.update(zip(names, values))

    normals = cross / np.maximum(double_area[:, None], 1e-12)
    result.update({f"normal_abs_{axis}": float(np.abs(normals[:, i]).mean()) for i, axis in enumerate("xyz")})
    manifold_positions = first[counts == 2]
    if len(manifold_positions):
        face_a, face_b = face_index[manifold_positions], face_index[manifold_positions + 1]
        dihedral = np.clip(np.abs((normals[face_a] * normals[face_b]).sum(1)), 0, 1)
    else: dihedral = np.zeros(0)
    names, values = _stats(dihedral, "adjacent_normal_cos"); result.update(zip(names, values))

    used = np.unique(faces)
    adjacency = sparse.coo_matrix(
        (np.ones(2 * len(unique_edges), dtype=np.uint8),
         (np.r_[unique_edges[:, 0], unique_edges[:, 1]], np.r_[unique_edges[:, 1], unique_edges[:, 0]])),
        shape=(len(vertices), len(vertices)),
    ).tocsr()
    _, labels = connected_components(adjacency, directed=False)
    _, component_sizes = np.unique(labels[used], return_counts=True)
    result["log_components"] = float(np.log1p(len(component_sizes)))
    result["largest_component_ratio"] = float(component_sizes.max() / len(used))
    result["unused_vertex_ratio"] = float(1 - len(used) / len(vertices))
    degree = np.asarray(adjacency.sum(1)).ravel()[used]
    names, values = _stats(degree, "vertex_degree"); result.update(zip(names, values))
    rounded = np.round(vn / 1e-7).astype(np.int64)
    result["duplicate_vertex_ratio"] = float(1 - len(np.unique(rounded, axis=0)) / len(vertices))
    return result


def extract_render_features(png_path: str) -> dict[str, float]:
    """View-wise occupancy/detail statistics, useful for scale and partial defects."""
    with Image.open(png_path) as image:
        image = image.convert("RGB"); width, height = image.size
        columns, rows = (3, 2) if width >= height else (2, 3)
        arrays = []
        for row in range(rows):
            for column in range(columns):
                crop = image.crop((round(column * width / columns), round(row * height / rows),
                                   round((column + 1) * width / columns), round((row + 1) * height / rows)))
                arrays.append(np.asarray(crop.resize((96, 96)), dtype=np.float32) / 255)
    result: dict[str, float] = {}
    occupancy, bbox_fill, detail, saturation = [], [], [], []
    for array in arrays:
        distance_from_white = 1 - array.min(2)
        mask = distance_from_white > .04
        occupancy.append(float(mask.mean()))
        if mask.any():
            yy, xx = np.where(mask)
            bbox_fill.append(float((yy.max() - yy.min() + 1) * (xx.max() - xx.min() + 1) / mask.size))
        else: bbox_fill.append(0.0)
        gray = array.mean(2)
        detail.append(float((np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()) / 2))
        saturation.append(float((array.max(2) - array.min(2))[mask].mean()) if mask.any() else 0.0)
    for name, values in (("occupancy", occupancy), ("render_bbox", bbox_fill), ("render_detail", detail), ("render_saturation", saturation)):
        values = np.asarray(values)
        result.update({f"{name}_mean": float(values.mean()), f"{name}_std": float(values.std()),
                       f"{name}_min": float(values.min()), f"{name}_max": float(values.max())})
    result["nearly_empty_views"] = float((np.asarray(occupancy) < .015).sum())
    result["view_occupancy_ratio"] = float(min(occupancy) / max(max(occupancy), 1e-8))
    return result


def mesh_features(npz_path: str) -> np.ndarray:
    values = extract_mesh_features(npz_path)
    return np.asarray(list(values.values()), dtype=np.float32)


FEATURE_NAMES: list[str] = []  # Retained only for compatibility with the original baseline.
