"""Untrained PointNeXt CPU architecture/gradient smoke using explicit reference grouping.
No weights/network/GPU; grouping substitution is not converted-checkpoint equivalence.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ['HF_HUB_OFFLINE']='1';os.environ['CUDA_VISIBLE_DEVICES']=''
import json,time,sys,importlib.metadata,hashlib
from pathlib import Path
import torch,torch_pointcloud as tp
import torch_pointcloud.layers.pointnext_blocks as blocks
ROOT=Path(__file__).resolve().parents[1]

def cpu_fps(pos,batch,ratio,random_start=False):
 if random_start:raise ValueError('Reference smoke fixes eval grouping')
 selected=[]
 for b in batch.unique(sorted=True):
  rows=(batch==b).nonzero().flatten();x=pos[rows].detach();count=int(__import__('math').ceil(len(rows)*ratio));old=0;distance=torch.full((len(rows),),float('inf'));p=[]
  for _ in range(count):
   p.append(rows[old]);distance=torch.minimum(distance,(x-x[old]).square().sum(-1));old=int(distance.argmax())
  selected.extend(p)
 return torch.stack(selected)

def cpu_radius(x,y,r,batch_x,batch_y,max_num_neighbors):
 row=[];col=[]
 for j in range(len(y)):
  indices=((batch_x==batch_y[j]) & ((x.detach()-y[j].detach()).square().sum(-1)<r*r)).nonzero().flatten()[:max_num_neighbors]
  row.extend([j]*len(indices));col.extend(indices.tolist())
 return torch.tensor(row,dtype=torch.long),torch.tensor(col,dtype=torch.long)

def main():
 torch.set_num_threads(2);torch.manual_seed(42);start=time.monotonic();model,info=tp.create_model('pointnext-sm-c64.modelnet40.openpoints',task='classification',pretrained=False,return_info=True);model.eval();count=sum(p.numel() for p in model.parameters())
 blocks.fps=cpu_fps;blocks.radius=cpu_radius
 class CPUGroupMax(torch.nn.Module):
  def forward(self,x,batch):return torch.stack([x[batch==b].max(0).values for b in batch.unique(sorted=True)])
 model.global_pool=CPUGroupMax()
 x=torch.randn(2048,3,requires_grad=True);x.data/=x.data.norm(dim=1).amax();batch=torch.arange(2).repeat_interleave(1024)
 nodes,pos,b=model.forward_features(x,x,batch);features=model.forward_head(nodes,pos,b,pre_logits=True);features.square().mean().backward();first=next(model.parameters())
 result={'model':'pointnext-sm-c64.modelnet40.openpoints','pretrained':False,'parameters':count,'weight_grad_adam_gib':count*16/2**30,'feature_shape':list(features.shape),'input_points_per_item':1024,'batch':2,'version':importlib.metadata.version('torch-pointcloud'),'stem_grad_finite_nonzero':bool(torch.isfinite(first.grad).all() and first.grad.abs().sum()>0),'input_grad_finite_nonzero':bool(torch.isfinite(x.grad).all() and x.grad.abs().sum()>0),'seconds':time.monotonic()-start,'reference_grouping_substitution':True,'original_torch_cluster_available':False,'original_torch_scatter_available':False,'strict_pretrained_verified':False,'GPU':False,'weights_downloaded':False,'limitation':'Actual torch_cluster and torch_scatter dependencies missing. Reference FPS/ball query validates architecture and gradients only; native radius truncation/CUDA ties need later equivalence.','transform':str(info['transform'])}
 (ROOT/'reports/single19_pointnext_cpu.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
