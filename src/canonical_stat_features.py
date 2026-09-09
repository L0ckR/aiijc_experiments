"""Coordinate ordering for v2 mesh statistics without welding or reorienting faces."""
import numpy as np
from src.stat_features_v2 import mesh_statistics_v2


def canonical_order(vertices, faces):
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
            or faces.dtype.kind not in 'iu' or not len(faces)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('Finite indexed triangle mesh required')
    permutation = np.lexsort((vertices[:, 2], vertices[:, 1], vertices[:, 0]))
    inverse = np.empty(len(vertices), dtype=np.int64)
    inverse[permutation] = np.arange(len(vertices))
    ordered_vertices = vertices[permutation]
    remapped_faces = inverse[faces]
    keys = ordered_vertices[remapped_faces].reshape(len(faces), 9)
    order = np.lexsort(tuple(keys[:, column] for column in range(8, -1, -1)))
    return ordered_vertices, remapped_faces[order]


def canonical_statistics(vertices, faces, seed=42):
    return mesh_statistics_v2(*canonical_order(vertices, faces), seed=seed)
