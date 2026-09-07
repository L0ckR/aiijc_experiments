import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import json,hashlib,time,resource
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
FOLDS=Path('experiments/baseline_and_other/models/models/folds.csv')
REF=Path('reports/single19_error_oracle_audit/fold0_cross_calibrated.npz')

def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 start=time.monotonic();labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');folds=pd.read_csv(FOLDS).set_index('item_id');z=np.load(REF,allow_pickle=False);ids=z['ids'];targets=[c for c in labels.columns if c.startswith('OUTPUT:')];y=labels.loc[ids,targets].to_numpy(int)
 assert np.array_equal(y,z['y']) and (folds.loc[ids,'fold']==0).all()
 pred=z['predictions'][z['names'].tolist().index('siglip_metric')];q=targets.index('OUTPUT:quality');error=pred[:,q]!=y[:,q];results={};hashes={str(p):digest(p) for p in [FOLDS,REF,Path('data/AIC_data/train.csv'),Path(__file__)]}
 for name,cache in [('siglip','data/siglip2_so400m384'),('dino','data/dinov2_b336')]:
  path=Path(cache);cache_ids=pd.read_csv(path/'train_ids.csv').item_id.astype(str);assert cache_ids.is_unique and len(cache_ids)==8964
  raw=np.load(path/'train.npy',mmap_mode='r');assert raw.shape[0]==len(cache_ids) and raw.shape[1]==6
  vectors=np.empty((len(cache_ids),raw.shape[-1]),np.float32)
  for i in range(0,len(raw),256):vectors[i:i+256]=np.asarray(raw[i:i+256]).mean(1)
  assert np.isfinite(vectors).all();norm=np.linalg.norm(vectors,axis=1,keepdims=True);assert (norm>0).all();vectors/=norm
  train_idx=np.flatnonzero(folds.loc[cache_ids,'fold'].isin([1,2]).to_numpy());train_ids=cache_ids.iloc[train_idx].to_numpy(dtype=str);query_idx=pd.Index(cache_ids).get_indexer(ids);assert (query_idx>=0).all() and not set(ids)&set(train_ids)
  train_y=labels.loc[train_ids,targets].to_numpy(int);inds=[];sims=[]
  for i in range(0,len(ids),256):
   sim=vectors[query_idx[i:i+256]]@vectors[train_idx].T
   # Exact stable ordering; ties resolved by fixed cache row order, no label access.
   top=np.argsort(-sim,axis=1,kind='stable')[:,:15];inds.append(top);sims.append(np.take_along_axis(sim,top,axis=1))
  nn=np.concatenate(inds);similarity=np.concatenate(sims);neighbor_y=train_y[nn];table=pd.DataFrame({'item_id':ids,'quality':y[:,q],'baseline_quality_error':error,'nn1_id':train_ids[nn[:,0]],'nn1_cosine':similarity[:,0],'nn1_quality':neighbor_y[:,0,q]})
  for target in ['quality','lowpoly','simple']:
   j=targets.index('OUTPUT:'+target);table[target]=y[:,j]
   for k in [1,5,15]:
    pos=neighbor_y[:,:k,j].mean(1);table[f'{target}_knn{k}_positive_fraction']=pos;table[f'{target}_knn{k}_agreement']=np.where(y[:,j]==1,pos,1-pos)
  groups={'all':np.ones(len(ids),bool),'quality_FP':error&(y[:,q]==0),'quality_TN':(~error)&(y[:,q]==0),'quality_FN':error&(y[:,q]==1),'quality_TP':(~error)&(y[:,q]==1)}
  for target in ['lowpoly','simple']:
   j=targets.index('OUTPUT:'+target)
   for status,mask in [('error',error),('correct',~error)]:groups[f'{target}_positive_quality_{status}']=(y[:,j]==1)&mask
  summary={}
  for group,mask in groups.items():
   summary[group]={'n':int(mask.sum()),'nn1_cosine_mean':float(similarity[mask,0].mean()),'nn1_cosine_median':float(np.median(similarity[mask,0]))}
   for col in table.columns:
    if '_agreement' in col or '_positive_fraction' in col:summary[group][col]=float(table.loc[mask,col].mean())
  pairs=[]
  for group in ['quality_FP','quality_FN']:
   mask=groups[group]&(neighbor_y[:,0,q]!=y[:,q]);candidate=np.flatnonzero(mask);ordered=candidate[np.argsort(-similarity[candidate,0],kind='stable')][:5]
   for i in ordered:pairs.append({'stratum':group,'query_id':str(ids[i]),'neighbor_id':str(train_ids[nn[i,0]]),'cosine':float(similarity[i,0]),'neighbor_fold':int(folds.loc[train_ids[nn[i,0]],'fold']),'query_labels':[s[7:] for s,v in zip(targets,y[i]) if v],'neighbor_labels':[s[7:] for s,v in zip(targets,neighbor_y[i,0]) if v]})
  table.to_csv(OUT/f'{name}_queries.csv',index=False);np.savez_compressed(OUT/f'{name}_neighbors.npz',query_ids=ids,train_ids=train_ids,neighbor_indices=nn,cosines=similarity)
  results[name]={'cache':cache,'shape':list(raw.shape),'query_count':len(ids),'reference_count':len(train_ids),'train_quality_prevalence':float(train_y[:,q].mean()),'summary':summary,'top_quality_disagreement_pairs':pairs,'nn1_different_quality_total':int((neighbor_y[:,0,q]!=y[:,q]).sum()),'same_quality_cosine_median':float(np.median(similarity[neighbor_y[:,0,q]==y[:,q],0])),'different_quality_cosine_median':float(np.median(similarity[neighbor_y[:,0,q]!=y[:,q],0]))}
  for file in ['train.npy','train_ids.csv','config.json']:hashes[str(path/file)]=digest(path/file)
 result={'baseline':'saved siglip_metric fold0 crosscal; not new full-OOF blend','method':'raw frozen six-view mean then L2 normalize; cosine exact NN; reference folds1/2 only; k1/5/15 predeclared; no labels used in search','results':results,'seconds':time.monotonic()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'threads':2,'training':False,'gpu':False,'source_hashes':hashes}
 (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 for name,r in results.items():
  print(name,'different',r['nn1_different_quality_total'])
  for g,s in r['summary'].items():print(g,s['n'],round(s['quality_knn5_agreement'],4),round(s['nn1_cosine_mean'],4))
  print(r['top_quality_disagreement_pairs'][:1],r['top_quality_disagreement_pairs'][5:6])
if __name__=='__main__':main()
