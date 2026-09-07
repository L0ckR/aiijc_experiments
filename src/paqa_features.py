"""Deterministic mesh-NPZ preprocessing for the pinned 3D-PAQA/PTv3 contract.

This module deliberately implements only data preparation.  It does not import
Torch, QT, or model weights, so the CPU preparation cache is portable to the
separate evaluator runtime.  The operation order mirrors 3D-PAQA tag v1.0:
surface sampling -> coordinate normalization -> feature normalization ->
GridSample(mode='train') -> shuffle_point.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

GRID_SIZE = 0.02
BASE_SEED = 123456
FEATURE_ORDER = ("coord", "color", "normal", "metallic", "roughness")
INPUT_CHANNELS = 11


class PAQAInputError(ValueError):
    """A mesh cannot produce a valid PTv3 input; callers must record its ID."""


def stable_item_seed(item_id: str, base_seed: int = BASE_SEED) -> int:
    """Return a process-independent 32-bit seed from the canonical object ID."""
    digest = hashlib.sha256(str(item_id).encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "little") + int(base_seed)) % (2**32)


def _require_mesh(vertices: np.ndarray, faces: np.ndarray, item_id: str) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise PAQAInputError(f"{item_id}: vertices must have shape [N,3], got {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise PAQAInputError(f"{item_id}: faces must have shape [M,3], got {faces.shape}")
    if len(vertices) == 0 or len(faces) == 0:
        raise PAQAInputError(f"{item_id}: mesh has no surface")
    if not np.issubdtype(vertices.dtype, np.number) or not np.issubdtype(faces.dtype, np.integer):
        raise PAQAInputError(f"{item_id}: vertices must be numeric and faces integer")
    if not np.isfinite(vertices).all():
        raise PAQAInputError(f"{item_id}: non-finite vertices")
    if int(faces.min()) < 0 or int(faces.max()) >= len(vertices):
        raise PAQAInputError(f"{item_id}: face index out of bounds")
    return vertices.astype(np.float32, copy=False), faces.astype(np.int64, copy=False)


def _sample_surface(
    vertices: np.ndarray, faces: np.ndarray, n_points: int, rng: np.random.RandomState, item_id: str
) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted barycentric sampling and per-face normals, without repair."""
    if n_points <= 0:
        raise ValueError("n_points must be positive")
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    if not np.isfinite(double_area).all():
        raise PAQAInputError(f"{item_id}: non-finite face areas")
    usable = double_area > 0.0
    if not usable.any():
        raise PAQAInputError(f"{item_id}: every face is degenerate")
    # Zero-area triangles have zero probability; they are retained in the source
    # mesh rather than silently repairing it.
    probability = double_area / double_area.sum(dtype=np.float64)
    face_index = rng.choice(len(faces), size=n_points, replace=True, p=probability)
    chosen = tri[face_index]
    r1 = rng.random_sample(n_points).astype(np.float32)
    r2 = rng.random_sample(n_points).astype(np.float32)
    sqrt_r1 = np.sqrt(r1)
    points = (
        (1.0 - sqrt_r1)[:, None] * chosen[:, 0]
        + (sqrt_r1 * (1.0 - r2))[:, None] * chosen[:, 1]
        + (sqrt_r1 * r2)[:, None] * chosen[:, 2]
    ).astype(np.float32, copy=False)
    normals = (cross[face_index] / double_area[face_index, None]).astype(np.float32, copy=False)
    if not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise PAQAInputError(f"{item_id}: sampling produced non-finite points or normals")
    return points, normals


def _normalize_like_qt(coord: np.ndarray, color: np.ndarray, metallic: np.ndarray, roughness: np.ndarray, item_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact arithmetic/order of qt.data.utils pc_normalize and feat_normalize."""
    coord = coord.astype(np.float32, copy=True)
    coord -= np.mean(coord, axis=0)
    radius = float(np.max(np.sqrt(np.sum(coord ** 2, axis=1))))
    if not np.isfinite(radius) or radius <= 0.0:
        raise PAQAInputError(f"{item_id}: zero/non-finite maximum radius after centering")
    coord /= radius
    if color.max() > 1.0:
        color = color / 255.0
    color = (color - 0.5) * 2.0
    if metallic.max() > 1.0:
        metallic = (metallic.astype(np.float32) / 255.0 - 0.5) * 2.0
    if roughness.max() > 1.0:
        roughness = (roughness.astype(np.float32) / 255.0 - 0.5) * 2.0
    arrays = (coord.astype(np.float32), color.astype(np.float32), metallic.astype(np.float32), roughness.astype(np.float32))
    if not all(np.isfinite(array).all() for array in arrays):
        raise PAQAInputError(f"{item_id}: QT normalization produced non-finite features")
    return arrays


def _fnv_hash_vec(array: np.ndarray) -> np.ndarray:
    """The FNV64-1A implementation in qt.data.utils.GridSample."""
    arr = np.asarray(array).copy().astype(np.uint64, copy=False)
    hashed = np.uint64(14695981039346656037) * np.ones(arr.shape[0], dtype=np.uint64)
    for column in range(arr.shape[1]):
        hashed *= np.uint64(1099511628211)
        hashed = np.bitwise_xor(hashed, arr[:, column])
    return hashed


def _grid_sample_and_shuffle(
    coord: np.ndarray,
    color: np.ndarray,
    normal: np.ndarray,
    metallic: np.ndarray,
    roughness: np.ndarray,
    rng: np.random.RandomState,
    item_id: str,
    grid_size: float = GRID_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replicate QT GridSample(mode='train') selection and shuffle_point."""
    scaled = coord / np.array(grid_size)
    grid_coord = np.floor(scaled).astype(np.int64)
    grid_coord -= grid_coord.min(axis=0)
    key = _fnv_hash_vec(grid_coord)
    idx_sort = np.argsort(key)
    key_sort = key[idx_sort]
    _, counts = np.unique(key_sort, return_counts=True)
    starts = np.cumsum(np.insert(counts, 0, 0)[:-1])
    # NB: QT draws from [0, count.max()) and then applies modulo count per cell.
    # This nonuniform choice is retained exactly for input compatibility.
    selected = idx_sort[starts + rng.randint(0, int(counts.max()), size=counts.size) % counts]
    grid_coord = grid_coord[selected]
    feat = np.concatenate(
        [coord[selected], color[selected], normal[selected], metallic[selected, None], roughness[selected, None]], axis=1
    ).astype(np.float32, copy=False)
    coord = coord[selected].astype(np.float32, copy=False)
    order = np.arange(len(coord))
    rng.shuffle(order)
    coord, grid_coord, feat = coord[order], grid_coord[order], feat[order]
    if len(coord) == 0 or feat.shape[1] != INPUT_CHANNELS:
        raise PAQAInputError(f"{item_id}: voxelization yielded invalid input shape {feat.shape}")
    if not np.isfinite(coord).all() or not np.isfinite(feat).all():
        raise PAQAInputError(f"{item_id}: non-finite voxelized input")
    if int(grid_coord.min()) < 0 or int(grid_coord.max()) > 100000:
        raise PAQAInputError(f"{item_id}: grid_coord outside QT guard range")
    return coord, grid_coord, feat


@dataclass(frozen=True)
class PAQAInput:
    item_id: str
    coord: np.ndarray
    grid_coord: np.ndarray
    feat: np.ndarray
    seed: int
    source_points: int

    def as_npz(self) -> dict[str, np.ndarray]:
        return {
            "item_id": np.asarray(self.item_id),
            "coord": self.coord.astype(np.float32, copy=False),
            "grid_coord": self.grid_coord.astype(np.int64, copy=False),
            "feat": self.feat.astype(np.float32, copy=False),
            "seed": np.asarray(self.seed, dtype=np.uint32),
            "source_points": np.asarray(self.source_points, dtype=np.int32),
            "voxel_points": np.asarray(len(self.coord), dtype=np.int32),
        }


def prepare_paqa_input(mesh_path: str | Path, item_id: str, n_points: int = 150_000, base_seed: int = BASE_SEED) -> PAQAInput:
    """Prepare one raw mesh NPZ into the exact 11-channel PTv3 evaluator input."""
    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        raise PAQAInputError(f"{item_id}: missing mesh file {mesh_path}")
    try:
        with np.load(mesh_path, allow_pickle=False) as mesh:
            if set(mesh.files) != {"vertices", "faces"}:
                raise PAQAInputError(f"{item_id}: expected exactly vertices/faces, got {mesh.files}")
            vertices, faces = _require_mesh(mesh["vertices"], mesh["faces"], item_id)
    except PAQAInputError:
        raise
    except Exception as exc:
        raise PAQAInputError(f"{item_id}: unable to read mesh NPZ ({type(exc).__name__}: {exc})") from exc
    seed = stable_item_seed(item_id, base_seed)
    rng = np.random.RandomState(seed)
    coord, normal = _sample_surface(vertices, faces, n_points, rng, item_id)
    color = np.full_like(coord, 255.0, dtype=np.float32)
    metallic = np.ones(n_points, dtype=np.float32)
    roughness = np.ones(n_points, dtype=np.float32)
    coord, color, metallic, roughness = _normalize_like_qt(coord, color, metallic, roughness, item_id)
    coord, grid_coord, feat = _grid_sample_and_shuffle(coord, color, normal, metallic, roughness, rng, item_id)
    return PAQAInput(item_id=str(item_id), coord=coord, grid_coord=grid_coord, feat=feat, seed=seed, source_points=n_points)


def load_paqa_input(path: str | Path) -> PAQAInput:
    """Load a cache item and validate the contract expected by Astra's runtime."""
    with np.load(path, allow_pickle=False) as data:
        needed = {"item_id", "coord", "grid_coord", "feat", "seed", "source_points", "voxel_points"}
        missing = needed.difference(data.files)
        if missing:
            raise PAQAInputError(f"{path}: missing keys {sorted(missing)}")
        item_id = str(data["item_id"].item())
        coord, grid_coord, feat = data["coord"], data["grid_coord"], data["feat"]
        if coord.ndim != 2 or coord.shape[1] != 3 or grid_coord.shape != coord.shape or feat.shape != (len(coord), 11):
            raise PAQAInputError(f"{path}: invalid cached shapes")
        if not np.isfinite(coord).all() or not np.isfinite(feat).all():
            raise PAQAInputError(f"{path}: non-finite cached input")
        if grid_coord.dtype.kind not in "iu" or grid_coord.min() < 0 or grid_coord.max() > 100000:
            raise PAQAInputError(f"{path}: invalid cached grid coordinates")
        return PAQAInput(item_id, coord.astype(np.float32, copy=False), grid_coord.astype(np.int64, copy=False), feat.astype(np.float32, copy=False), int(data["seed"]), int(data["source_points"]))
