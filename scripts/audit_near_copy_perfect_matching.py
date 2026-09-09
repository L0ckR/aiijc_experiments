"""One tolerance-constrained coordinate bijection, followed by triangle comparison."""
import argparse,hashlib,json,resource,signal,time,traceback
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(tri,oriented):
 t=np.asarray(tri,np.int64)
 if oriented:t=np.take_along_axis(t,(np.argmin(t,axis=1)[:,None]+np.arange(3))%3,axis=1)
 else:t=np.sort(t,axis=1)
 t=np.ascontiguousarray(t);keys=t.view(np.dtype((np.void,t.dtype.itemsize*3))).reshape(-1);return np.unique(keys,return_counts=True)
def compare(a,b,oriented):
 ka,ca=canonical(a,oriented);kb,cb=canonical(b,oriented);_,ia,ib=np.intersect1d(ka,kb,return_indices=True);matched=int(np.minimum(ca[ia],cb[ib]).sum());return {'matched_triangle_instances':matched,'a_only_instances':len(a)-matched,'b_only_instances':len(b)-matched,'multiset_equal':matched==len(a)==len(b)}
def main(c):
 start=time.monotonic();out=Path(c['output']);out.mkdir(exist_ok=True);assert not (out/'results.json').exists()
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 assert c['relative_tolerance']==1e-5 and c['workers']==4
 # scipy API guard: columns matched to each row, augmenting path required.
 toy=csr_matrix(np.array([[1,1],[1,0]],np.int8));tm=maximum_bipartite_matching(toy,perm_type='column');assert tm.tolist()==[1,0]
 meshes=[]
 for p in [c['mesh_a'],c['mesh_b']]:
  with np.load(p,allow_pickle=False) as z:v=z['vertices'].astype(np.float64);f=z['faces']
  assert np.isfinite(v).all() and f.dtype.kind in 'iu' and f.min()>=0 and f.max()<len(v)
  u,inv=np.unique(v,axis=0,return_inverse=True);meshes.append((u,inv[f],len(v)))
 (a,fa,na),(b,fb,nb)=meshes;diag=float(np.linalg.norm(np.maximum(a.max(0),b.max(0))-np.minimum(a.min(0),b.min(0))));tol=c['relative_tolerance']*diag
 neighbors=cKDTree(b).query_ball_point(a,tol,workers=4,return_sorted=True);degrees=np.fromiter((len(x) for x in neighbors),np.int64,count=len(a));edges=int(degrees.sum());assert edges<=c['max_graph_edges'],'graph edge resource guard'
 indptr=np.r_[0,np.cumsum(degrees)];indices=np.concatenate(neighbors).astype(np.int32);graph=csr_matrix((np.ones(edges,np.int8),indices,indptr),shape=(len(a),len(b)));matching=maximum_bipartite_matching(graph,perm_type='column');matched=int((matching>=0).sum());perfect=matched==len(a)==len(b);r={'status':'completed','relative_tolerance':c['relative_tolerance'],'absolute_tolerance':tol,'common_bbox_diagonal':diag,'unique_coordinate_classes':[len(a),len(b)],'graph_edges':edges,'a_singleton_neighbors':int((degrees==1).sum()),'a_ambiguous_neighbors':int((degrees>1).sum()),'max_degree':int(degrees.max()),'matched_rows':matched,'perfect_coordinate_matching_exists':perfect,'labels_read':False,'input_sha256':c['input_sha256']}
 if perfect:
  assert len(np.unique(matching))==len(b);dist=np.linalg.norm(a-b[matching],axis=1);assert dist.max()<=tol
  mapped=matching[fa];r['chosen_mapping_distances']={'mean':float(dist.mean()),'max':float(dist.max()),'max_normalized':float(dist.max()/diag)};r['triangles']={'unoriented':compare(mapped,fb,False),'oriented_cyclic':compare(mapped,fb,True),'globally_reversed_cyclic':compare(mapped[:,[0,2,1]],fb,True)};mp=out/'matching.npz';np.savez_compressed(mp,a_unique_to_b_unique=matching,a_unique_coordinates=a,b_unique_coordinates=b);r['matching_sha256']=sha(mp)
 r.update(seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,limitations=['One deterministic maximum matching on coordinate-radius graph; no search for a topology-preserving matching among alternatives.','Exact coordinate welding defines classes; duplicate vertex incidence/attributes are not preserved by this quotient test.','No ICP, tolerance tuning, label access or fold changes. Point-coordinate matching alone is not mesh identity.']);(out/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);c=json.loads(Path(ap.parse_args().config).read_text())
 def timeout(*args):raise TimeoutError('180second resource deadline')
 signal.signal(signal.SIGALRM,timeout);signal.alarm(180)
 try:main(c)
 except BaseException as e:
  Path(c['output']).mkdir(exist_ok=True);(Path(c['output'])/'failure.json').write_text(json.dumps({'status':'failed','error':repr(e),'traceback':traceback.format_exc()},indent=2)+'\n');raise
 finally:signal.alarm(0)
