"""Experimental raw-mesh DORA input adapter; NOT official Blender sampler equivalence.
No remeshing/welding, face-normal repair or removal of boundary geometry.
"""
import hashlib,numpy as np

def sample_raw(vertices,faces,item,count=32768):
 v=np.asarray(vertices,np.float64);f=np.asarray(faces)
 if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not np.issubdtype(f.dtype,np.integer) or not len(f) or count<1:raise ValueError('Invalid schema')
 if not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid geometry')
 if len(f)>100000:raise ValueError('Bounded sampler prototype face budget exceeded')
 tri=v[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);areas=np.linalg.norm(cross,axis=1);valid=areas>1e-12
 if not valid.any():raise ValueError('No nondegenerate area')
 normals=cross/np.maximum(areas[:,None],1e-12)
 seed=int.from_bytes(hashlib.sha256(('single19-dora:'+str(item)).encode()).digest()[:8],'little');rng=np.random.default_rng(seed)
 centroid=(v.max(0)+v.min(0))/2;extent=np.ptp(v,axis=0);scale=extent.max()/2
 if scale<=1e-12:raise ValueError('Zero extent')
 def uniform():
  face=rng.choice(len(f),count,p=areas/areas.sum());u=np.sqrt(rng.random((count,1)));t=rng.random((count,1));xyz=(1-u)*tri[face,0]+u*(1-t)*tri[face,1]+u*t*tri[face,2]
  return np.c_[(xyz-centroid)/scale,normals[face]].astype(np.float32)
 coarse=uniform()
 edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);owners=np.tile(np.arange(len(f)),3);edges.sort(axis=1);keep=edges[:,0]!=edges[:,1];edges=edges[keep];owners=owners[keep]
 unique,inverse,counts=np.unique(edges,axis=0,return_inverse=True,return_counts=True);order=np.argsort(inverse,kind='stable');starts=np.r_[0,np.cumsum(counts)[:-1]]
 candidates=np.flatnonzero(counts==2);a=owners[order[starts[candidates]]];b=owners[order[starts[candidates]+1]]
 dot=np.sum(normals[a]*normals[b],axis=1);sharp=valid[a]&valid[b]&(dot<np.cos(np.deg2rad(15)));selected_edges=unique[candidates[sharp]];a=a[sharp];b=b[sharp]
 fallback=len(selected_edges)==0
 if fallback:salient=uniform()
 else:
  endpoints=v[selected_edges];length=np.linalg.norm(endpoints[:,1]-endpoints[:,0],axis=1);k=rng.choice(len(length),count,p=length/length.sum());t=rng.random((count,1));xyz=endpoints[k,0]*(1-t)+endpoints[k,1]*t
  # Choose an actual adjacent face normal; do not smooth across an inverted seam.
  side=np.where(rng.random(count)<.5,a[k],b[k]);salient=np.c_[(xyz-centroid)/scale,normals[side]].astype(np.float32)
 stats={'faces':len(f),'vertices':len(v),'degenerate_faces':int((~valid).sum()),'boundary_edges':int((counts==1).sum()),'nonmanifold_edges':int((counts>2).sum()),'sharp_manifold_edges':len(selected_edges),'sharp_fallback_uniform':fallback,'coincident_extra_vertices':len(v)-len(np.unique(v,axis=0)),'raw_centroid':centroid.tolist(),'raw_extent':extent.tolist(),'normal_policy':'raw face winding retained; sharp sample picks one incident face, NOT Blender averaged edge/vertex normals','input_normalized_for_encoder':True,'no_mesh_repair':True}
 for cloud in [coarse,salient]:
  if not np.isfinite(cloud).all() or np.abs(cloud[:,:3]).max()>1.00001 or not np.allclose(np.linalg.norm(cloud[:,3:],axis=1),1,atol=1e-5):raise ValueError('Output invariant failed')
 return coarse,salient,stats
