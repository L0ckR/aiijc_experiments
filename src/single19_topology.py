"""True shared-index-edge connected face patches, without repair or welding."""
from collections import deque
import numpy as np


def connected_patches(vertices, faces, patches=32, width=64, seed=42, csr=False, max_faces=1_000_000):
    v=np.asarray(vertices,dtype=np.float64);f=np.asarray(faces,dtype=np.int64)
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not len(f):
        raise ValueError('invalid_mesh_shape')
    if not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):raise ValueError('invalid_mesh_values')
    if len(f)>max_faces:raise ValueError('face_budget_exceeded')
    # Retain original indices; coincident positions do not silently create topology.
    edges=np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    owner=np.repeat(np.arange(len(f)),3)
    order=np.lexsort((edges[:,1],edges[:,0]));edges=edges[order];owner=owner[order]
    starts=np.r_[0,np.flatnonzero(np.any(edges[1:]!=edges[:-1],axis=1))+1,len(edges)]
    degrees=np.diff(starts)
    if np.sum(degrees[(degrees>2)&(edges[starts[:-1],0]!=edges[starts[:-1],1])].astype(np.int64)**2)>8_000_000:raise ValueError('nonmanifold_budget_exceeded')
    if csr:
        from .single19_topology_csr import adjacency_csr
        adjacency,boundary,nonmanifold=adjacency_csr(edges,owner,starts,len(f))
    else:
        adjacency=[set() for _ in range(len(f))];boundary=np.zeros(len(f),np.float32);nonmanifold=np.zeros(len(f),np.float32)
        for a,b in zip(starts[:-1],starts[1:]):
            members=np.unique(owner[a:b])
            if edges[a,0]==edges[a,1]:continue
            if len(members)==1:boundary[members]+=1
            elif len(members)>2:nonmanifold[members]+=1
            for x in members:
                adjacency[x].update(int(y) for y in members if y!=x)
        adjacency=[sorted(a) for a in adjacency]
    extent=np.ptp(v,axis=0).max();extent=max(float(extent),1e-12)
    tri=v[f];centers=(tri.mean(1)-v.mean(0))/extent
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)
    normals=cross/np.maximum(area[:,None],1e-30)
    features=np.c_[centers,normals,np.log1p(area/extent**2),boundary,nonmanifold,(area<=1e-20).astype(float)].astype(np.float32)
    rng=np.random.default_rng(seed);roots=rng.choice(len(f),patches,replace=len(f)<patches)
    indices=np.full((patches,width),-1,np.int32);mask=np.zeros((patches,width),bool)
    graph=np.zeros((patches,width,width),bool);x=np.zeros((patches,width,features.shape[1]),np.float32)
    for p,root in enumerate(roots):
        q=deque([int(root)]);seen={int(root)};chosen=[]
        while q and len(chosen)<width:
            face=q.popleft();chosen.append(face)
            for neighbor in adjacency[face]:
                if neighbor not in seen:seen.add(neighbor);q.append(neighbor)
        indices[p,:len(chosen)]=chosen;mask[p,:len(chosen)]=True;x[p,:len(chosen)]=features[chosen]
        local={face:i for i,face in enumerate(chosen)}
        for i,face in enumerate(chosen):
            for neighbor in adjacency[face]:
                if neighbor in local:graph[p,i,local[neighbor]]=True
    return {'face_ids':indices,'mask':mask,'adjacency':graph,'features':x}, {'faces':len(f),'vertices':len(v),'shared_edge_pairs':sum(map(len,adjacency))//2,'isolated_face_fraction':sum(len(a)==0 for a in adjacency)/len(f),'nonmanifold_edge_groups':int(np.sum(degrees>2))}


def verify_patches(faces, result):
    f=np.asarray(faces)
    for ids,mask,graph in zip(result['face_ids'],result['mask'],result['adjacency']):
        count=int(mask.sum())
        if not np.array_equal(mask,np.arange(len(mask))<count):raise AssertionError('noncontiguous_mask')
        chosen=ids[mask]
        if len(set(chosen.tolist()))!=count or np.any(chosen<0) or np.any(chosen>=len(f)):raise AssertionError('invalid_local_ids')
        if not np.array_equal(graph,graph.T) or np.diag(graph).any() or graph[~mask].any():raise AssertionError('invalid_graph')
        for i,j in zip(*np.nonzero(np.triu(graph,1))):
            if len(set(f[ids[i]].tolist()) & set(f[ids[j]].tolist()))<2:raise AssertionError('not_shared_edge')
        visited={0};todo=[0]
        while todo:
            i=todo.pop()
            for j in np.flatnonzero(graph[i,:count]):
                if int(j) not in visited:visited.add(int(j));todo.append(int(j))
        if len(visited)!=count:raise AssertionError('disconnected_patch')
    return True
