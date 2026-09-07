"""Bounded CPU reference adapter, not a native PointMamba implementation."""
import importlib.util
from pathlib import Path
import numpy as np
import torch
RADIUS=0.03162277660168379
HILBERT=Path('reports/single19_pointmamba_candidate/metadata/converted_hilbert.py')

def fps(x,count):
 x=np.asarray(x,dtype=np.float64)
 if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all() or len(x)<count or count<1:raise ValueError('Invalid FPS input')
 chosen=np.empty(count,np.int64);dist=np.full(len(x),np.inf);cur=0
 for i in range(count):
  chosen[i]=cur;dist=np.minimum(dist,((x-x[cur])**2).sum(1));dist[chosen[:i+1]]=-1;cur=int(np.argmax(dist))
 return chosen

def adapter(raw_xyz,policy='bbox_unit',remove_origin=True):
 xyz=np.asarray(raw_xyz,dtype=np.float64).copy()
 if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():raise ValueError('Invalid points')
 if policy=='bbox_unit':
  scale=np.ptp(xyz,axis=0).max()/2
  if scale<=0:raise ValueError('Zero extent')
  xyz=(xyz-(xyz.max(0)+xyz.min(0))/2)/scale
 elif policy!='metric':raise ValueError('Unknown policy')
 keep=(np.linalg.norm(xyz,axis=1)>RADIUS) if remove_origin else np.ones(len(xyz),bool)
 indices=np.flatnonzero(keep)
 sampled=indices[fps(xyz[keep],2048)];points=xyz[sampled].astype(np.float32)
 centers=fps(points,128);d=((points[centers,None,:].astype(float)-points[None,:,:])**2).sum(2)
 neighbors=np.argsort(d,axis=1,kind='stable')[:,:32]
 grid=np.floor(points[centers].astype(float)/.02).astype(np.int64);grid-=grid.min(0);depth=max(int(grid.max()).bit_length(),1)
 spec=importlib.util.spec_from_file_location('pinned_hilbert',HILBERT);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 codes=[module.encode(torch.from_numpy(g.copy()),num_dims=3,num_bits=depth).numpy() for g in (grid,grid[:,[1,0,2]])]
 orders=np.stack([np.argsort(c,kind='stable') for c in codes])
 return dict(points=points,sample_indices=sampled,centers=centers,neighbors=neighbors,orders=orders),dict(removed=int((~keep).sum()),input_points=len(xyz),depth=depth,duplicate_codes=[128-len(np.unique(c)) for c in codes],policy=policy,remove_origin=remove_origin)
