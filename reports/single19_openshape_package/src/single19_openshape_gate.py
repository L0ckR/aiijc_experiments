"""Standalone deterministic OpenShape quality model; no image branch."""
import hashlib
import numpy as np
import torch
from torch import nn
from src.openshape_features import prepare_openshape_points

def item_seed(item):return int.from_bytes(hashlib.sha256(('single19-openshape:'+str(item)).encode()).digest()[:4],'little')

def raw_geometry(vertices):
 v=np.asarray(vertices,dtype=np.float64)
 if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all():raise ValueError('Invalid vertices')
 return np.r_[v.mean(0),np.ptp(v,axis=0)].astype(np.float32)

def sample_item(vertices,faces,item,count=10000):
 # Chunk triangles to avoid n_faces×3×3 float64 materialization on multi-million-face meshes.
 v=np.asarray(vertices);f=np.asarray(faces)
 if count<4 or v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not np.issubdtype(f.dtype,np.integer) or not len(f):raise ValueError('Invalid mesh arrays')
 if not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid vertex/face values')
 area=np.empty(len(f),np.float64)
 for start in range(0,len(f),65536):
  tri=np.asarray(v[f[start:start+65536]],dtype=np.float64)
  area[start:start+len(tri)]=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
 total=area.sum()
 if not np.isfinite(area).all() or total<=0:raise ValueError('Degenerate mesh surface')
 rng=np.random.default_rng(item_seed(item));selected=np.asarray(v[f[rng.choice(len(f),size=count,p=area/total)]],dtype=np.float64)
 u=np.sqrt(rng.random((count,1)));w=rng.random((count,1));xyz=(1-u)*selected[:,0]+u*(1-w)*selected[:,1]+u*w*selected[:,2]
 xyz-=xyz.mean(axis=0,keepdims=True);scale=np.linalg.norm(xyz,axis=1).max()
 if not np.isfinite(scale) or scale<=1e-12:raise ValueError('Degenerate sampled cloud')
 xyz=(xyz/scale).astype(np.float32)
 return np.concatenate([xyz,np.full_like(xyz,.4)],axis=1).T.copy()

def encode_items(encoder,points,seeds):
 """Local FPS RNG context per item, independent of batch order/worker/optimizer RNG."""
 if len(points)!=len(seeds):raise ValueError('One deterministic seed required per input item')
 rows=[]
 for point,seed in zip(points,seeds):
  index=point.device.index if point.is_cuda else None
  if point.is_cuda and index is None:index=torch.cuda.current_device()
  devices=[index] if point.is_cuda else []
  with torch.random.fork_rng(devices=devices):
   torch.random.default_generator.manual_seed(int(seed))
   if point.is_cuda:torch.cuda.default_generators[index].manual_seed(int(seed))
   with torch.amp.autocast('cuda',enabled=point.is_cuda):row=encoder(point.unsqueeze(0))
   rows.append(row.float())
 return torch.cat(rows)

class QualityHead(nn.Module):
 def __init__(self,dim=1280):
  super().__init__();self.net=nn.Sequential(nn.LayerNorm(dim+6),nn.Linear(dim+6,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,11))
 def forward(self,features,geometry):return self.net(torch.cat([features.float(),geometry.float()],1))

class Standalone(nn.Module):
 def __init__(self,encoder,head,train_encoder):
  super().__init__();self.encoder=encoder;self.head=head;self.train_encoder=train_encoder
  encoder.requires_grad_(train_encoder)
 def train(self,mode=True):
  super().train(mode);self.encoder.eval() # Freeze BN buffers in both arms, keep affine gradients if enabled.
  return self
 def forward(self,points,geometry,seeds):
  if self.train_encoder:features=encode_items(self.encoder,points,seeds)
  else:
   with torch.no_grad():features=encode_items(self.encoder,points,seeds)
  return self.head(features,geometry)
