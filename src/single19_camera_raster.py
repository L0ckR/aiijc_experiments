"""Small dependency-free CPU reference: orthographic, flat normals, two-sided z-buffer.
No imported renderer code. Raw coordinates are preserved; no object normalization.
"""
import numpy as np

def axis_bases():
 eye=np.eye(3);out=[]
 for axis in range(3):
  for sign in [-1,1]:
   toward=eye[axis]*sign
   for upaxis in range(3):
    if upaxis==axis:continue
    for upsign in [-1,1]:
     up=eye[upaxis]*upsign;right=np.cross(up,toward)
     out.append(np.stack([right,up,toward]))
 return out

def render(vertices,faces,basis,size=128,halfspan=.5):
 v=np.asarray(vertices,np.float64);f=np.asarray(faces);basis=np.asarray(basis,np.float64)
 if size<2 or halfspan<=0 or v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not np.issubdtype(f.dtype,np.integer):raise ValueError('Invalid schema')
 if not np.isfinite(v).all() or not np.allclose(basis@basis.T,np.eye(3),atol=1e-6) or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid geometry/basis')
 view=v@basis.T;screen=np.stack([(view[:,0]/halfspan+1)*size/2,(1-view[:,1]/halfspan)*size/2],1)
 depth=np.full((size,size),-np.inf);rgb=np.full((size,size,3),255,np.uint8)
 for face in f:
  t=screen[face];q=view[face];normal=np.cross(q[1]-q[0],q[2]-q[0]);length=np.linalg.norm(normal)
  if length<1e-12:continue
  normal/=length
  if normal[2]<0:normal=-normal # Explicit two-sided face-forward convention, not inferred correctness.
  lo=np.maximum(np.floor(t.min(0)).astype(int),0);hi=np.minimum(np.ceil(t.max(0)).astype(int),size-1)
  if np.any(hi<lo):continue
  xx,yy=np.meshgrid(np.arange(lo[0],hi[0]+1)+.5,np.arange(lo[1],hi[1]+1)+.5)
  den=(t[1,1]-t[2,1])*(t[0,0]-t[2,0])+(t[2,0]-t[1,0])*(t[0,1]-t[2,1])
  if abs(den)<1e-12:continue
  a=((t[1,1]-t[2,1])*(xx-t[2,0])+(t[2,0]-t[1,0])*(yy-t[2,1]))/den
  b=((t[2,1]-t[0,1])*(xx-t[2,0])+(t[0,0]-t[2,0])*(yy-t[2,1]))/den;c=1-a-b
  z=a*q[0,2]+b*q[1,2]+c*q[2,2];sl=np.s_[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
  update=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(z>depth[sl]);depth[sl][update]=z[update];rgb[sl][update]=np.round((normal+1)*127.5).astype(np.uint8)
 return rgb,np.isfinite(depth)
