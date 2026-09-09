"""Visible localized topology, with exact welded edges and a shared normal z-buffer."""
import ctypes,hashlib,os,subprocess
from pathlib import Path
import numpy as np
from src.native_normal_raster import prepare_mesh
from src.flat_smooth_raster import canonical_bases

_LIB=None

def prepare_localized(vertices,faces):
 v=np.asarray(vertices,np.float64);f=np.asarray(faces)
 if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu' or not len(f) or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid mesh; no silent index repair')
 # Exact welding only. Remove triangles collapsed by exact coordinates or zero area.
 u,inv=np.unique(v,axis=0,return_inverse=True);f=inv[f];center=(u.min(0)+u.max(0))/2;scale=np.linalg.norm(u-center,axis=1).max()
 if not np.isfinite(scale) or scale<=0:raise ValueError('Degenerate extent')
 vv=(u-center)/scale;t=vv[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);length=np.linalg.norm(n,axis=1);valid=length>0;dropped=int((~valid).sum());f=f[valid];n=n[valid]/length[valid,None]
 if not len(f):raise ValueError('No nondegenerate faces')
 # Edge index e is opposite barycentric vertex e.
 edges=np.stack([f[:,[1,2]],f[:,[2,0]],f[:,[0,1]]],axis=1).reshape(-1,2);edges.sort(axis=1)
 unique,inverse,count=np.unique(edges,axis=0,return_inverse=True,return_counts=True);order=np.argsort(inverse,kind='stable');start=np.r_[0,np.cumsum(count)[:-1]];signal=np.zeros((len(unique),3),np.float64);signal[count==1,1]=1;signal[count>2,2]=1
 manifold=np.flatnonzero(count==2);owners=np.repeat(np.arange(len(f)),3);i=owners[order[start[manifold]]];j=owners[order[start[manifold]+1]];signal[manifold,0]=np.arccos(np.clip((n[i]*n[j]).sum(1),-1,1))/np.pi
 perface=np.ascontiguousarray(signal[inverse].reshape(len(f),3,3));mesh=prepare_mesh(u,f,normalization='sphere',margin=1.05)
 meta={'input_vertices':len(v),'exact_welded_vertices':len(u),'input_faces':int(len(valid)),'valid_faces':len(f),'dropped_zero_area_faces':dropped,'edges':len(unique),'boundary_edges':int((count==1).sum()),'manifold_edges':int((count==2).sum()),'nonmanifold_edges':int((count>2).sum()),'max_dihedral_over_pi':float(signal[:,0].max()),'welding':'exact coordinates','normalization':'bbox center then shared max vertex radius, margin1.05'}
 return mesh,perface,meta

def library():
 global _LIB
 if _LIB is None:
  source=Path(__file__).with_suffix('.cpp');h=hashlib.sha256(source.read_bytes()).hexdigest()[:20];out=source.parent.parent/'work/localized_edge_raster';out.mkdir(parents=True,exist_ok=True);target=out/f'{h}.so'
  if not target.exists():
   tmp=target.with_suffix(f'.{os.getpid()}.so');subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(tmp)],check=True,capture_output=True);tmp.replace(target)
  _LIB=ctypes.CDLL(str(target));ptr=lambda d:np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS');_LIB.raster_localized_edges.argtypes=[ptr(np.float64),ptr(np.int64),ptr(np.float64),ptr(np.float64),ctypes.c_int64,ctypes.c_int,ptr(np.float32),ptr(np.float32),ptr(np.uint8),ptr(np.float64),ctypes.c_double,ptr(np.float32)];_LIB.raster_localized_edges.restype=ctypes.c_int
 return _LIB

def render_localized(mesh,edge_signal,basis,size=336,edge_width=1.25):
 basis=np.asarray(basis,np.float64)
 if basis.shape!=(3,3) or not np.allclose(basis@basis.T,np.eye(3),atol=1e-8,rtol=0) or not 8<=size<=4096 or edge_width<=0:raise ValueError('Invalid camera/render config')
 flat=np.zeros((size,size,3),np.float32);smooth=np.zeros_like(flat);mask=np.zeros((size,size),np.uint8);maps=np.zeros_like(flat)
 arr=[np.ascontiguousarray(x@basis.T) for x in (mesh.vertices,mesh.area_normals,mesh.vertex_normals)]
 rc=library().raster_localized_edges(arr[0],mesh.faces,arr[1],arr[2],len(mesh.faces),size,flat,smooth,mask,edge_signal,edge_width,maps)
 if rc:raise RuntimeError('Raster failed')
 from scripts.render_twelve_view_probe import shade
 rgb=shade(flat,mask.astype(bool))
 alpha=.75*maps.max(2,keepdims=True);overlay=np.round(rgb*(1-alpha)+255*maps*alpha).clip(0,255).astype(np.uint8)
 return rgb,maps,mask.astype(bool),overlay
