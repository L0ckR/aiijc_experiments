"""
Mesh -> feature point cloud sampler.

This is a *vendored, trimmed* copy of the surface-sampling logic in
    qa3d/QT/objaverse_utils/mesh2pc_sampling.py  ::  sample_pc_features()

We vendor it (instead of importing) for two reasons:
  1. The original module does `import open3d` at top-level, which is often not
     installed in the evaluator (QT) runtime and would break the import.
  2. The (coord, normal, color, roughness, metallic) extraction here is the
     *data contract* the evaluator was trained on. Keeping a faithful copy makes
     the agent repo self-contained for asset I/O while the evaluator stays the
     single source of truth for the model.

IMPORTANT: the per-point feature definitions below must stay byte-for-byte
identical to the training-time sampler, otherwise scores drift. If QT's
mesh2pc_sampling.py changes, mirror the change here.
"""
from __future__ import annotations

import numpy as np
import trimesh


def _has_attr(obj, attr_name):
    return hasattr(obj, attr_name) and getattr(obj, attr_name) is not None


def _barycentric_weights(p, a, b, c):
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = np.sum(v0 * v0, axis=1)
    d01 = np.sum(v0 * v1, axis=1)
    d11 = np.sum(v1 * v1, axis=1)
    d02 = np.sum(v0 * v2, axis=1)
    d12 = np.sum(v1 * v2, axis=1)

    area_tot = d00 * d11 - d01 * d01
    area_pca = d11 * d02 - d01 * d12
    area_pba = d00 * d12 - d01 * d02

    v = area_pca / area_tot
    w = area_pba / area_tot
    u = 1 - w - v

    return np.stack([u, v, w], axis=1)


def sample_pc_features(glb_path, n_points):
    """Sample `n_points` surface points with (xyz, normal, rgb, roughness, metallic).

    Returns
    -------
    positions   : (N, 3) float
    normals     : (N, 3) float
    vertex_colors : (N, 3) float   rgb, [0,1] if textured else 255 (white)
    roughness   : (N,)   float
    metallic    : (N,)   float
    no_texture  : bool
    no_material : bool
    no_attr     : bool
    """
    has_uvs = True
    no_texture = False
    no_material = False
    no_attr = False

    try:
        scene_or_mesh = trimesh.load(glb_path)
    except Exception as e:
        raise RuntimeError(f"could not load glb ({type(e).__name__}: {e}). Regenerate the mesh.")
    if isinstance(scene_or_mesh, trimesh.Scene):
        mesh = scene_or_mesh.dump(concatenate=True)
    else:
        mesh = scene_or_mesh

    # --- validity guards: a weak agent can export degenerate / huge / NaN meshes.
    # Raise a CLEAR error (propagates -> score_asset nonzero -> evaluate_asset tells
    # the agent to regenerate) instead of crashing cryptically or scoring garbage.
    if not isinstance(mesh, trimesh.Trimesh) or len(getattr(mesh, "faces", [])) == 0 \
            or len(getattr(mesh, "vertices", [])) == 0:
        raise RuntimeError("degenerate mesh: 0 vertices/faces (no real surface). Regenerate.")
    if len(mesh.vertices) > 5_000_000:
        raise RuntimeError(f"mesh too large: {len(mesh.vertices):,} verts (> 5M). Regenerate smaller.")
    if not np.isfinite(mesh.vertices).all():
        raise RuntimeError("mesh has non-finite vertex coordinates (NaN/inf). Regenerate.")
    ext = np.asarray(mesh.extents, dtype=np.float64)
    if ext.size != 3 or not np.isfinite(ext).all() or float(ext.max()) <= 1e-9:
        raise RuntimeError("mesh has a zero/infinite bounding box. Regenerate.")

    # === Sample positions on the surface ===
    positions, face_indices = mesh.sample(n_points, return_index=True)

    faces = mesh.faces[face_indices]
    v0 = mesh.vertices[faces[:, 0]]
    v1 = mesh.vertices[faces[:, 1]]
    v2 = mesh.vertices[faces[:, 2]]

    # === Normals (per sampled face) ===
    normals = mesh.face_normals[face_indices]

    # === UV (barycentric interpolation) ===
    if _has_attr(mesh.visual, "uv"):
        uv0 = mesh.visual.uv[faces[:, 0]]
        uv1 = mesh.visual.uv[faces[:, 1]]
        uv2 = mesh.visual.uv[faces[:, 2]]

        bary_weights = _barycentric_weights(positions, v0, v1, v2)
        uvs = (bary_weights[:, [0]] * uv0
               + bary_weights[:, [1]] * uv1
               + bary_weights[:, [2]] * uv2)
        uvs = np.clip(uvs, 1e-6, 1 - 1e-6)
    else:
        has_uvs = False

    if _has_attr(mesh.visual, "material"):
        # === Albedo / base color ===
        base_factor = mesh.visual.material.baseColorFactor if _has_attr(mesh.visual.material, "baseColorFactor") else [255, 255, 255, 255]
        base_factor = np.array(base_factor[:3], dtype=np.float32) / 255.0

        if has_uvs and _has_attr(mesh.visual.material, "baseColorTexture"):
            tex = np.array(mesh.visual.material.baseColorTexture.convert("RGB")).astype(np.float32) / 255.0
            tex = tex * base_factor
            tex_h, tex_w = tex.shape[:2]
            px = (uvs[:, 0] * (tex_w - 1)).astype(np.int32)
            py = ((1 - uvs[:, 1]) * (tex_h - 1)).astype(np.int32)  # flip y
            vertex_colors = tex[py, px]
        else:
            no_texture = True
            vertex_colors = np.full_like(positions, 255)  # white

        # === Metallic / roughness ===
        r_factor = mesh.visual.material.roughnessFactor if _has_attr(mesh.visual.material, "roughnessFactor") else 1
        m_factor = mesh.visual.material.metallicFactor if _has_attr(mesh.visual.material, "metallicFactor") else 1

        if has_uvs and _has_attr(mesh.visual.material, "metallicRoughnessTexture"):
            mr_tex = np.array(mesh.visual.material.metallicRoughnessTexture.convert("RGB"))
            mr_h, mr_w = mr_tex.shape[:2]
            px = (uvs[:, 0] * (mr_w - 1)).astype(np.int32)
            py = ((1 - uvs[:, 1]) * (mr_h - 1)).astype(np.int32)  # flip y
            vertex_mrs = mr_tex[py, px]
            roughness = vertex_mrs[:, 1] * r_factor
            metallic = vertex_mrs[:, 2] * m_factor
        else:
            no_material = True
            roughness = np.full((len(positions),), 1.0)
            metallic = np.full((len(positions),), 1.0)
    else:
        no_attr = True
        vertex_colors = np.full_like(positions, 255)
        roughness = np.full((len(positions),), 1.0)
        metallic = np.full((len(positions),), 1.0)

    return positions, normals, vertex_colors, roughness, metallic, no_texture, no_material, no_attr


def glb_to_npy_dict(glb_path, n_points):
    """Sample a mesh and return a dict with the *exact keys the evaluator dataset
    expects*: coord, normal, color, roughness, metallic.

    Note the rename rgb -> color: QT's mesh2pc_sampling saves 'rgb', but
    ObjaverseDataset reads feat_keys=['coord','color','normal','metallic','roughness'].
    """
    xyz, normal, rgb, roughness, metallic, no_tex, no_mat, no_attr = sample_pc_features(glb_path, n_points)
    data = {
        "coord": xyz.astype(np.float32),
        "normal": normal.astype(np.float32),
        "color": rgb.astype(np.float32),
        "roughness": roughness.astype(np.float32),
        "metallic": metallic.astype(np.float32),
    }
    meta = {
        "npts": int(xyz.shape[0]),
        "no_texture": bool(no_tex),
        "no_material": bool(no_mat),
        "no_attr": bool(no_attr),
    }
    return data, meta
