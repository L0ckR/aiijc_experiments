"""CPU occupancy reference for FCGF; no native sparse model execution."""
import numpy as np


def occupancy(xyz, policy='metric', voxel_size=.025):
    xyz = np.asarray(xyz, dtype=np.float64).copy()
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('Expected finite nonempty Nx3 XYZ')
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError('Invalid grid size')
    scale = 1.
    center = np.zeros(3)
    if policy == 'bbox_unit':
        scale = np.ptp(xyz, axis=0).max() / 2
        center = (xyz.max(0) + xyz.min(0)) / 2
        if scale <= 0:
            raise ValueError('Zero extent')
        xyz = (xyz - center) / scale
    elif policy != 'metric':
        raise ValueError('Unknown scale policy')
    q = np.floor(xyz / voxel_size)
    limit = np.iinfo(np.int32)
    if q.min() < limit.min or q.max() > limit.max:
        raise ValueError('Coordinates exceed native int32 contract')
    unique, indices, inverse, counts = np.unique(q.astype(np.int32), axis=0,
        return_index=True, return_inverse=True, return_counts=True)
    features = np.ones((len(unique), 1), np.float32)
    result = dict(coords=np.column_stack((np.zeros(len(unique), np.int32), unique)),
        features=features, indices=indices, inverse=inverse, counts=counts)
    stats = dict(input_points=len(xyz), occupied_voxels=len(unique),
        retained_fraction=len(unique)/len(xyz), merged_fraction=1-len(unique)/len(xyz),
        max_cell_multiplicity=int(counts.max()), near_origin_points=int((np.linalg.norm(xyz,axis=1)<.025).sum()),
        near_origin_points_discarded_by_radius=0, coordinate_scale=float(scale), center=center.tolist(),
        policy=policy, voxel_size=voxel_size)
    return result, stats
