"""Label-free area/count distributions of triangle centroids on coarse 3D grids."""
import numpy as np


def spatial_mesh_features(vertices,faces,max_faces=200000):
    v=np.asarray(vertices,dtype=np.float64);f=np.asarray(faces,dtype=np.int64)
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3:
        raise ValueError('Expected triangular mesh arrays')
    if not np.isfinite(v).all():raise ValueError('Nonfinite vertices')
    if not len(v) or not len(f):return np.zeros(1152,dtype=np.float32)
    if f.min()<0 or f.max()>=len(v):raise ValueError('Invalid face index')
    if len(f)>max_faces:
        f=f[np.random.default_rng(42).choice(len(f),max_faces,replace=False)]
    low=v.min(0);extent=(v.max(0)-low).max()
    if extent<=0:return np.zeros(1152,dtype=np.float32)
    center=(v.max(0)+low)/2
    tri=(v[f]-center)/extent+.5
    centroid=tri.mean(1)
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    result=[]
    for bins in [4,8]:
        for weights in [None,area]:
            hist=np.histogramdd(centroid,bins=bins,range=[(0,1)]*3,weights=weights)[0]
            result.append((hist/max(hist.sum(),1e-12)).ravel())
    return np.concatenate(result).astype(np.float32)
