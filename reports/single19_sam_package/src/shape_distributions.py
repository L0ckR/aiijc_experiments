"""D2/A3/D3-inspired surface statistics, not an exact paper reproduction."""
import numpy as np


def shape_distributions(points,seed=42):
    p=np.asarray(points,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<4 or not np.isfinite(p).all():raise ValueError('Invalid points')
    p=p-p.mean(0);scale=np.linalg.norm(p,axis=1).max()
    if scale<1e-12:raise ValueError('Degenerate points')
    p/=scale;n=len(p);rng=np.random.default_rng(seed)
    i=rng.integers(n,size=4096);a=rng.integers(1,n,size=4096);b=rng.integers(1,n-1,size=4096)
    b+=b>=a
    u=p[(i+a)%n]-p[i];v=p[(i+b)%n]-p[i]
    nu=np.linalg.norm(u,axis=1);nv=np.linalg.norm(v,axis=1)
    valid=nu*nv>1e-12
    angles=np.arccos(np.clip((u[valid]*v[valid]).sum(1)/(nu[valid]*nv[valid]),-1,1))
    if not len(angles):raise ValueError('No valid angles')
    area=np.sqrt(.5*np.linalg.norm(np.cross(u,v),axis=1))
    features=[]
    for values,limit in [(nu,2.),(angles,np.pi),(area,np.sqrt(2.))]:
        hist=np.histogram(np.clip(values,0,limit),bins=32,range=(0,limit))[0]/len(values)
        features.extend([*hist,*np.quantile(values,[.1,.25,.5,.75,.9,.99]),values.mean(),values.std()])
    return np.asarray(features,dtype=np.float32)
