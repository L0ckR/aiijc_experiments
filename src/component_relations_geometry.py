"""Label-blind exact-weld full vertex-connected surface components."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def labels_for(n,f):
 # Two edges per face suffice for vertex connectivity; no topology sampling.
 e=np.concatenate([f[:,[0,1]],f[:,[1,2]]]);g=coo_matrix((np.ones(len(e),bool),(e[:,0],e[:,1])),shape=(n,n)).tocsr();_,lab=connected_components(g,directed=False);return lab

def decompose(vertices,faces,top_k=8):
 v=np.asarray(vertices,np.float64);f=np.asarray(faces)
 if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid mesh: no silent repairs')
 u,inv=np.unique(v,axis=0,return_inverse=True);wf=inv[f];center=(u.min(0)+u.max(0))/2;diag=float(np.linalg.norm(u.max(0)-u.min(0)))
 if not np.isfinite(diag) or diag<=0:raise ValueError('Zero extent')
 vn=(u-center)/diag;tri=vn[wf];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2;valid=area>0
 if not valid.any():raise ValueError('No positive-area faces')
 raw=f[valid];wf=wf[valid];rawlab=labels_for(len(v),raw);raw_components=len(np.unique(rawlab[raw[:,0]]));lab=labels_for(len(u),wf)
 # Canonical unordered triangle ordering makes additive reductions permutation stable.
 wf=np.sort(wf,axis=1);wf=wf[np.lexsort(wf.T[::-1])];tri=vn[wf];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2;classes,owner=np.unique(lab[wf[:,0]],return_inverse=True);n=len(classes);ar=np.bincount(owner,weights=area,minlength=n);fc=np.bincount(owner,minlength=n);cent=np.stack([np.bincount(owner,weights=area*tri[:,:,k].mean(1),minlength=n)/ar for k in range(3)],1)
 lows=np.full((n,3),np.inf);highs=np.full((n,3),-np.inf)
 for k in range(3):np.minimum.at(lows[:,k],owner,tri[:,:,k].min(1));np.maximum.at(highs[:,k],owner,tri[:,:,k].max(1))
 sizes=highs-lows;order=np.lexsort((classes,cent[:,2],cent[:,1],cent[:,0],-ar));ratios=ar/ar.sum();selected=order[:top_k];overflow=order[top_k:];slot_cent=np.zeros((top_k+1,3));slot_area=np.zeros(top_k+1);slot_size=np.zeros((top_k+1,3));slot_valid=np.zeros(top_k+1,bool);slot_counts=np.zeros(top_k+1,np.int64)
 for k,j in enumerate(selected):slot_cent[k]=cent[j];slot_area[k]=ratios[j];slot_size[k]=sizes[j];slot_valid[k]=True;slot_counts[k]=1
 if len(overflow):slot_cent[top_k]=(cent[overflow]*ar[overflow,None]).sum(0)/ar[overflow].sum();slot_area[top_k]=ratios[overflow].sum();slot_size[top_k]=highs[overflow].max(0)-lows[overflow].min(0);slot_valid[top_k]=True;slot_counts[top_k]=len(overflow)
 dist=np.linalg.norm(slot_cent[:,None]-slot_cent[None,:],axis=-1);pair_valid=slot_valid[:,None]&slot_valid[None,:];dist[~pair_valid]=0
 metadata={'input_vertices':len(v),'exact_welded_vertices':len(u),'input_faces':len(f),'valid_faces':int(valid.sum()),'zero_area_faces':int((~valid).sum()),'orphan_raw_vertices':len(v)-len(np.unique(raw)),'orphan_welded_vertices':len(u)-len(np.unique(wf)),'raw_surface_components':raw_components,'welded_surface_components':n,'top_k':top_k,'overflow_components':len(overflow),'overflow_area_fraction':float(slot_area[top_k]),'components_area_fraction_ge_1pct':int((ratios>=.01).sum()),'components_area_fraction_ge_01pct':int((ratios>=.001).sum()),'total_normalized_area':float(ar.sum()),'original_bbox_diagonal':diag,'connectivity':'vertex-connected positive-area faces after exact coordinate welding; point-touching surfaces merge','normalization':'shared bbox center/diagonal; no per-component resizing','meaningful_proxy':'surface-area fraction>=1% or0.1%, descriptive only; not measured projected foreground or semantic parts'}
 arrays={'component_area_fraction':ratios,'component_normalized_area':ar,'component_centroid':cent,'component_size':sizes,'component_face_count':fc,'ranked_component_indices':order,'slot_centroid':slot_cent,'slot_area_fraction':slot_area,'slot_size':slot_size,'slot_valid':slot_valid,'slot_component_count':slot_counts,'pair_centroid_distance':dist,'pair_valid':pair_valid}
 assert np.isclose(slot_area.sum(),1) and slot_counts.sum()==n and all(np.isfinite(a).all() for a in arrays.values());return metadata,arrays
