"""Deterministic surface-to-primitive residuals; no labels or pretrained weights."""
import numpy as np


def primitive_residuals(points):
    p=np.asarray(points,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<4 or not np.isfinite(p).all():
        raise ValueError('Require finite 3D points')
    p=p-p.mean(0)
    scale=np.sqrt(np.square(p).sum(1).mean())
    if scale<1e-12:raise ValueError('Degenerate points')
    p/=scale
    _,_,axes=np.linalg.svd(p,full_matrices=False)
    q=p@axes.T
    sphere=np.linalg.lstsq(np.column_stack([2*p,np.ones(len(p))]),np.square(p).sum(1),rcond=None)[0]
    distances=np.linalg.norm(p-sphere[:3],axis=1)
    residuals=[np.abs(q[:,2]),np.abs(distances-np.median(distances))]
    # PCA-axis cylinders are approximations, not global optimal cylinder fits.
    for axis in range(3):
        xy=np.delete(q,axis,axis=1)
        fit=np.linalg.lstsq(np.column_stack([2*xy,np.ones(len(p))]),np.square(xy).sum(1),rcond=None)[0]
        radius=np.linalg.norm(xy-fit[:2],axis=1)
        residuals.append(np.abs(radius-np.median(radius)))
    return np.asarray([value for r in residuals for value in
        [*np.quantile(r,[.1,.25,.5,.75,.9,.99]),r.mean(),np.sqrt(np.square(r).mean()),
         *(np.mean(r<threshold) for threshold in [.01,.025,.05,.1])]],dtype=np.float32)


def sample_surface(vertices,faces,seed=42):
    v=np.asarray(vertices,dtype=np.float64);f=np.asarray(faces,dtype=np.int64)
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not np.isfinite(v).all():raise ValueError('Invalid arrays')
    if not len(f) or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid faces')
    rng=np.random.default_rng(seed)
    if len(f)>200000:f=f[rng.choice(len(f),200000,replace=False)]
    tri=v[f];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    if not np.isfinite(area).all() or area.sum()<=0:raise ValueError('Invalid surface')
    selected=tri[rng.choice(len(f),2048,p=area/area.sum())]
    u=np.sqrt(rng.random((2048,1)));w=rng.random((2048,1))
    return (1-u)*selected[:,0]+u*(1-w)*selected[:,1]+u*w*selected[:,2]


def mesh_primitive_features(vertices,faces,seed=42):
    return primitive_residuals(sample_surface(vertices,faces,seed))
