"""Local Point-MAE-style stem only, not the complete Mamba3D encoder.

Stem adapted from Pang-Yatian/Point-MAE (MIT); see licenses/point_mae.txt.
FPS/KNN implemented with NumPy/SciPy to avoid legacy CUDA extensions.
"""
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree

CHECKPOINT = '/home/lockr/.cache/huggingface/hub/models--hanx--Mamba3D/snapshots/8203ecea6891d4aa43c9f13c572102aa6b661625/pretrain_pointmae/ckpt-last.pth'


class PointPatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.first_conv=nn.Sequential(nn.Conv1d(3,128,1),nn.BatchNorm1d(128),
            nn.ReLU(),nn.Conv1d(128,256,1))
        self.second_conv=nn.Sequential(nn.Conv1d(512,512,1),nn.BatchNorm1d(512),
            nn.ReLU(),nn.Conv1d(512,384,1))

    def forward(self, groups):
        b,g,n,_=groups.shape
        x=self.first_conv(groups.reshape(b*g,n,3).transpose(1,2))
        x=torch.cat([x.amax(2,keepdim=True).expand(-1,-1,n),x],dim=1)
        return self.second_conv(x).amax(2).reshape(b,g,384)

    def load_reviewed(self):
        state=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)['base_model']
        prefix='module.MAE_encoder.encoder.'
        self.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True)
        return self


def mesh_groups(vertices,faces,seed=42):
    """2048 area-sampled points, unit radius, 64 FPS groups of 32 neighbors.

    For >200k faces, uniformly subsample candidate faces first (approximation).
    """
    v=np.asarray(vertices,dtype=np.float64);f=np.asarray(faces,dtype=np.int64)
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not np.isfinite(v).all():
        raise ValueError('Invalid mesh arrays')
    if len(v)==0 or len(f)==0 or f.min()<0 or f.max()>=len(v):raise ValueError('Empty or invalid mesh')
    rng=np.random.default_rng(seed)
    if len(f)>200000:f=f[rng.choice(len(f),200000,replace=False)]
    tri=v[f]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    if not np.isfinite(area).all() or area.sum()<=0:raise ValueError('Zero or invalid surface area')
    picked=tri[rng.choice(len(f),2048,p=area/area.sum())]
    u=np.sqrt(rng.random((2048,1)));w=rng.random((2048,1))
    points=(1-u)*picked[:,0]+u*(1-w)*picked[:,1]+u*w*picked[:,2]
    points-=points.mean(0)
    points/=max(np.linalg.norm(points,axis=1).max(),1e-12)
    centers=[];dist=np.full(len(points),np.inf);idx=0
    for _ in range(64):
        centers.append(idx)
        dist=np.minimum(dist,((points-points[idx])**2).sum(1));idx=int(dist.argmax())
    center=points[centers]
    _,nearest=cKDTree(points).query(center,k=32)
    return (points[nearest]-center[:,None]).astype(np.float32)
