import torch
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

