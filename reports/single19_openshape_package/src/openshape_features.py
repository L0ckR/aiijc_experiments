"""Deterministic mesh preparation for the reviewed OpenShape PointBERT encoder."""
import numpy as np


def prepare_openshape_points(vertices, faces, count=10000, seed=42):
    """Area-sample a mesh and return OpenShape's [XYZ, neutral-RGB] input.

    The encoder was trained with centred, unit-ball 6D point clouds.  Meshes in
    this challenge contain no colour, so RGB is the documented neutral constant.
    """
    v=np.asarray(vertices,dtype=np.float64)
    f=np.asarray(faces,dtype=np.int64)
    if count<4 or v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3:
        raise ValueError('Require vertices (n,3), triangular faces, and at least four points')
    if not len(f) or f.min()<0 or f.max()>=len(v) or not np.isfinite(v).all():
        raise ValueError('Invalid mesh arrays')
    tri=v[f]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    total=area.sum()
    if not np.isfinite(area).all() or total<=0:
        raise ValueError('Degenerate mesh surface')
    rng=np.random.default_rng(seed)
    selected=tri[rng.choice(len(tri),size=count,p=area/total)]
    u=np.sqrt(rng.random((count,1)))
    w=rng.random((count,1))
    xyz=(1-u)*selected[:,0]+u*(1-w)*selected[:,1]+u*w*selected[:,2]
    xyz-=xyz.mean(axis=0,keepdims=True)
    scale=np.linalg.norm(xyz,axis=1).max()
    if not np.isfinite(scale) or scale<=1e-12:
        raise ValueError('Degenerate sampled point cloud')
    xyz=(xyz/scale).astype(np.float32)
    rgb=np.full_like(xyz,.4,dtype=np.float32)
    return np.concatenate([xyz,rgb],axis=1).T.copy()
