"""Exact welded topology for bounded-size meshes; explicit missing flag above limit."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def welded_topology(vertices, faces, max_faces=2_000_000):
    result = {"weld_topology_available": 0.0}
    if len(faces) > max_faces:
        return result
    if not len(vertices) or not len(faces):
        return result
    if not np.isfinite(vertices).all():
        return result
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        return result
    valid = ((faces >= 0) & (faces < len(vertices))).all(axis=1)
    faces = faces[valid]
    if not len(faces):
        return result
    vertices = np.asarray(vertices, dtype=np.float64)
    scale = max(float(np.ptp(vertices, axis=0).max()), 1e-12)
    quantized = np.rint((vertices - vertices.min(axis=0)) / (scale * 1e-7)).astype(np.int64)
    unique, inverse = np.unique(quantized, axis=0, return_inverse=True)
    faces = inverse[faces]
    degenerate = (faces[:, 0] == faces[:, 1]) | (faces[:, 0] == faces[:, 2]) | (faces[:, 1] == faces[:, 2])
    result["weld_collapsed_face_ratio"] = float(degenerate.mean())
    faces = faces[~degenerate]
    if not len(faces):
        return result
    count = len(unique)
    codes = []
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        lo, hi = np.minimum(faces[:, a], faces[:, b]), np.maximum(faces[:, a], faces[:, b])
        codes.append(lo * count + hi)
    edge, multiplicity = np.unique(np.concatenate(codes), return_counts=True)
    a, b = edge // count, edge % count
    graph = coo_matrix((np.ones(len(edge), dtype=np.uint8), (a, b)), shape=(count, count)).tocsr()
    _, component = connected_components(graph, directed=False)
    used = np.unique(faces)
    _, sizes = np.unique(component[used], return_counts=True)
    result.update({
        "weld_topology_available": 1.0,
        "weld_vertex_merge_ratio": float(1 - count / len(vertices)),
        "weld_boundary_edge_ratio": float(np.mean(multiplicity == 1)),
        "weld_nonmanifold_edge_ratio": float(np.mean(multiplicity > 2)),
        "weld_closed_edge_ratio": float(np.mean(multiplicity == 2)),
        "weld_log_components": float(np.log1p(len(sizes))),
        "weld_largest_component_ratio": float(sizes.max() / len(used)),
        "weld_small_component_vertex_ratio": float(sizes[sizes <= 10].sum() / len(used)),
        "weld_euler_over_faces": float((len(used) - len(edge) + len(faces)) / len(faces)),
        "weld_log_edges": float(np.log1p(len(edge))),
    })
    return result
