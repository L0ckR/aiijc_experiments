"""Deterministic face tokens for a bounded face-native MeshNet gate."""
import numpy as np
from scipy.spatial import cKDTree


def prepare_meshnet_faces(vertices,faces,count=500,seed=42):
    """Return normalized face tokens and three centroid-nearest local neighbors.

    Sampling is uniform over faces so tessellation/noise remains observable;
    this is a gate representation, not a mesh repair or simplification.
    """
    v=np.asarray(vertices,dtype=np.float64);f=np.asarray(faces,dtype=np.int64)
    if count<4 or v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3:
        raise ValueError('Require a triangular mesh and at least four face tokens')
    valid=np.isfinite(v).all(1)
    if not valid.any() or not len(f) or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid mesh arrays')
    f=f[valid[f].all(1)];tri=v[f]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)
    keep=np.isfinite(area)&(area>1e-12)
    if not keep.any():raise ValueError('Degenerate mesh surface')
    tri,cross,area=tri[keep],cross[keep],area[keep]
    lo=tri.reshape(-1,3).min(0);scale=np.ptp(tri.reshape(-1,3),axis=0).max()
    if not np.isfinite(scale) or scale<=1e-12:raise ValueError('Degenerate mesh extent')
    tri=(tri-lo)/scale
    rng=np.random.default_rng(seed);chosen=rng.choice(len(tri),count,replace=len(tri)<count)
    tri,cross,area=tri[chosen],cross[chosen],area[chosen]
    centers=tri.mean(1);corners=(tri-centers[:,None]).reshape(count,9)
    normals=cross/area[:,None]
    neighbors=cKDTree(centers).query(centers,k=4,workers=1)[1][:,1:]
    return (centers.T.astype(np.float32),corners.T.astype(np.float32),normals.T.astype(np.float32),
            neighbors.astype(np.int64))
