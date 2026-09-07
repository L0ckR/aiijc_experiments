"""Label-free surface boundary-loop/orientation diagnostics; no volume CFD claims."""
from __future__ import annotations
import numpy as np

def _one(v,f):
 v=np.asarray(v,float);f=np.asarray(f,np.int64)
 if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or len(f)==0 or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):raise ValueError('invalid mesh')
 tri=v[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)/2;valid=area>1e-12
 if not np.isfinite(cross).all() or not np.isfinite(area).all() or area.sum()<=0:raise ValueError('degenerate/nonfinite surface')
 edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);owner=np.tile(np.arange(len(f)),3);und=np.sort(edges,1);keys=und[:,0].astype(np.int64)*len(v)+und[:,1];order=np.argsort(keys);keys=keys[order];edges=edges[order];owner=owner[order]
 _,start,count=np.unique(keys,return_index=True,return_counts=True);boundary=count==1;man=count==2;be=edges[start[boundary]]; blen=np.linalg.norm(v[be[:,0]]-v[be[:,1]],axis=1) if len(be) else np.empty(0)
 # manifold orientation conflict: two stored directed halfedges should be opposite.
 conflict=[]
 for st,n in zip(start[man],count[man]):
  a,b=edges[st:st+n];conflict.append(float(np.array_equal(a,b)))
 # boundary graph degrees/components (loops degree2, chains degree1, branches >2)
 deg=np.bincount(be.ravel(),minlength=len(v)) if len(be) else np.zeros(len(v),int);active=np.flatnonzero(deg); seen=set(); comps=[]
 adj={x:[] for x in active}
 for a,b in be:adj[a].append(b);adj[b].append(a)
 for x in active:
  if x in seen:continue
  stack=[x];seen.add(x);nodes=[]
  while stack:
   q=stack.pop();nodes.append(q)
   for z in adj[q]:
    if z not in seen:seen.add(z);stack.append(z)
  comps.append(nodes)
 loop_nodes=[z for z in comps if all(deg[x]==2 for x in z)];loop=len(loop_nodes);chain=sum(any(deg[x]==1 for x in z) for z in comps);branch=sum(any(deg[x]>2 for x in z) for z in comps)
 bboxdiag=float(np.linalg.norm(v.max(0)-v.min(0)))
 unique_edges=edges[start]
 total_edge=float(np.linalg.norm(v[unique_edges[:,0]]-v[unique_edges[:,1]],axis=1).sum())
 component_index=np.full(len(v),-1,np.int64)
 for i,nodes in enumerate(comps):component_index[nodes]=i
 comp_lengths=np.bincount(component_index[be[:,0]],weights=blen,minlength=len(comps)) if len(be) else np.empty(0)
 loop_indices=[i for i,nodes in enumerate(comps) if all(deg[x]==2 for x in nodes)]
 loop_lengths=comp_lengths[loop_indices]
 largest_nodes=comps[loop_indices[int(np.argmax(loop_lengths))]] if len(loop_indices) else []
 span=float(np.linalg.norm(v[largest_nodes].max(0)-v[largest_nodes].min(0))) if largest_nodes else 0.
 diameter=span if len(largest_nodes)>512 else float(np.linalg.norm(v[largest_nodes,None]-v[None,largest_nodes],axis=-1).max(initial=0))
 maxloop=float(loop_lengths.max(initial=0))
 # face connected components weighted by triangle area
 parent=np.arange(len(f))
 def find(x):
  while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
  return x
 def join(a,b):
  a,b=find(a),find(b);parent[a]=b
 for st,n in zip(start[count>=2],count[count>=2]):
  for j in range(st+1,st+n):join(owner[st],owner[j])
 roots=np.array([find(i) for i in range(len(f))]);_,inv=np.unique(roots,return_inverse=True);shell=np.bincount(inv,weights=area);total=max(area.sum(),1e-12);frac=shell/total
 return np.array([len(be),blen.sum(),blen.max(initial=0),len(comps),loop,chain,branch,(deg==1).sum(),(deg>2).sum(),np.mean(conflict) if conflict else 0.,len(shell),frac.max(initial=0),(frac<.01).sum(),area[valid].sum()/total,blen.sum()/max(total_edge,1e-12),diameter/max(bboxdiag,1e-12),span/max(bboxdiag,1e-12),maxloop/max(blen.sum(),1e-12),max(comp_lengths,default=0.)/max(bboxdiag,1e-12),loop_lengths.sum()/max(blen.sum(),1e-12)],np.float32)
def features(vertices,faces,welded=False):
 if welded:
  v=np.asarray(vertices);_,idx=np.unique(v,axis=0,return_inverse=True);return _one(v[np.unique(idx,return_index=True)[1]],idx[np.asarray(faces)])
 return _one(vertices,faces)
def feature_names(prefix='raw_'):
 return [prefix+x for x in ('boundary_edges','boundary_length','boundary_max_edge','boundary_components','boundary_loops','boundary_chains','boundary_branches','boundary_endpoints','boundary_branch_vertices','orientation_conflict_fraction','area_components','area_largest_component_fraction','area_tiny_components','valid_area_fraction','boundary_length_fraction','largest_loop_diameter_or_span_bboxnorm','largest_loop_span_bboxnorm','max_loop_length_fraction','max_boundary_component_length_bboxnorm','closed_loop_boundary_length_fraction')]
