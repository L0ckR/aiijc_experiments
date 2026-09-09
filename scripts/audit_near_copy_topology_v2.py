"""Fixed-tolerance, geometry-only near-copy certificate for one preregistered pair."""
from __future__ import annotations
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(a):return [tuple(map(int,x)) for x in a]
def oriented(f):
 r1=f[:,[1,2,0]];r2=f[:,[2,0,1]]
 return np.asarray([min(tuple(x),tuple(y),tuple(z)) for x,y,z in zip(f,r1,r2)],dtype=np.int64)
def overlap(a,b):
 ca,cb=Counter(rows(a)),Counter(rows(b));return sum((ca&cb).values())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text())
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('pinned input changed: '+p)
 with np.load(c['mesh_a'],allow_pickle=False) as z:va=z['vertices'].astype(np.float64);fa=z['faces'].astype(np.int64)
 with np.load(c['mesh_b'],allow_pickle=False) as z:vb=z['vertices'].astype(np.float64);fb=z['faces'].astype(np.int64)
 if va.shape!=vb.shape or fa.ndim!=2 or fb.ndim!=2 or fa.shape[1:]!=(3,) or fb.shape[1:]!=(3,):raise ValueError('mesh shape mismatch')
 if not np.isfinite(va).all() or not np.isfinite(vb).all():raise ValueError('nonfinite vertices')
 lo=np.minimum(va.min(0),vb.min(0));hi=np.maximum(va.max(0),vb.max(0));diag=float(np.linalg.norm(hi-lo));tol=float(c['relative_tolerance']*diag)
 ua,inva=np.unique(va,axis=0,return_inverse=True);ub,invb=np.unique(vb,axis=0,return_inverse=True)
 da,ia=cKDTree(ub).query(ua,k=2,workers=c['workers']);db,ib=cKDTree(ua).query(ub,k=2,workers=c['workers'])
 mapping=ia[:,0]; forward_ok=da[:,0]<=tol; reverse_ok=db[:,0]<=tol
 unique_mapping=np.unique(mapping).size==len(mapping); inverse_consistent=np.array_equal(ib[mapping,0],np.arange(len(ua))) if unique_mapping else False
 ambiguity_a=int(np.sum(da[:,1]<=tol));ambiguity_b=int(np.sum(db[:,1]<=tol))
 valid=bool(forward_ok.all() and reverse_ok.all() and unique_mapping and inverse_consistent and ambiguity_a==0 and ambiguity_b==0)
 mapped=mapping[inva[fa]] if valid else np.empty((0,3),dtype=np.int64)
 canonical_b=invb[fb]
 unoriented_match=overlap(np.sort(mapped,1),np.sort(canonical_b,1)) if valid else 0
 oriented_match=overlap(oriented(mapped),oriented(canonical_b)) if valid else 0
 reversed_match=overlap(oriented(mapped[:,[0,2,1]]),oriented(canonical_b)) if valid else 0
 out={'status':'completed','decision':('sufficiently_strong_near_copy_evidence' if valid and unoriented_match==len(fa)==len(fb) else 'unresolved'),
      'pair':[c['item_a'],c['item_b']],'vertices':[len(va),len(vb)],'faces':[len(fa),len(fb)],'common_bbox_diagonal':diag,
      'relative_tolerance':c['relative_tolerance'],'absolute_tolerance':tol,
      'mapping':{'forward_within_tolerance':int(forward_ok.sum()),'reverse_within_tolerance':int(reverse_ok.sum()),
                 'unique_coordinate_classes':[len(ua),len(ub)],'duplicate_vertex_rows':[len(va)-len(ua),len(vb)-len(ub)],'unique_target_vertices':int(np.unique(mapping).size),'bijective_and_inverse_consistent':valid,
                 'ambiguous_vertices_a':ambiguity_a,'ambiguous_vertices_b':ambiguity_b,
                 'forward_max_distance':float(da[:,0].max()),'reverse_max_distance':float(db[:,0].max())},
      'triangles':{'unoriented_multiset_matches':unoriented_match,'oriented_cyclic_matches':oriented_match,'globally_reversed_cyclic_matches':reversed_match},
      'other_reviewed_pairs':'Summary only in pinned prior review; no additional geometry scan.',
      'limitations':['Tolerance was fixed from the prior scene-scale audit; this is exploratory near-copy evidence, not an exact identity certificate.','No ICP, label use, fold change, or relabeling.'],
      'config_sha256':sha(a.config),'runner_sha256':sha(__file__)}
 p=Path(c['output']);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
