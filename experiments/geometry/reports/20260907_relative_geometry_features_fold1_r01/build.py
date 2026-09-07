import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import json,hashlib,time,resource,datetime,platform
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
BASE=['log_faces','planarity','linearity','adjacent_normal_cos_mean','adjacent_normal_cos_std','adjacent_normal_cos_q10','render_detail_mean','render_detail_std','render_detail_max']
STAT=[f'render_gradient{k}_{s}' for k in [1,2,4] for s in ['mean','max','std']]+[f'tri_log_{v}_{s}' for v in ['aspect','area'] for s in ['mean','iqr','q90']]+[f'local_k{k}_{v}_{s}' for k in [8,24,64] for v in ['variation','roughness'] for s in ['mean','iqr']]
NAMES=BASE+STAT
SOURCES=['data/AIC_data/train_features.csv','data/AIC_data/train_stat_v1.csv','data/siglip2_so400m384/train.npy','data/siglip2_so400m384/train_ids.csv','data/siglip2_so400m384/config.json','experiments/baseline_and_other/models/models/folds.csv']
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def fit_transform(raw,fit):
 ref=np.where(np.isfinite(raw[fit]),raw[fit],np.nan);median=np.nanmedian(ref,axis=0);median=np.where(np.isfinite(median),median,0.0)
 x=np.where(np.isfinite(raw),raw,median);iqr=np.percentile(x[fit],75,axis=0)-np.percentile(x[fit],25,axis=0);scale=np.where(iqr>1e-12,iqr,1.)
 return x,median,scale,iqr
def relative(x,nn,scale):
 neighbors=x[nn];med=np.median(neighbors,axis=1);iqr=np.percentile(neighbors,75,axis=1)-np.percentile(neighbors,25,axis=1);rank=((neighbors<x[:,None,:]).sum(1)+.5*(neighbors==x[:,None,:]).sum(1))/nn.shape[1]
 return np.concatenate([(x-med)/scale,iqr/scale,rank],axis=1).astype(np.float32)
def main():
 start=time.monotonic();ids=pd.read_csv(SOURCES[3]).item_id.to_numpy(dtype=str);assert len(ids)==8964 and len(set(ids))==len(ids)
 folds=pd.read_csv(SOURCES[5]).set_index('item_id').loc[ids,'fold'].to_numpy(np.int8);fit=np.flatnonzero(np.isin(folds,[0,2]));assert len(fit)==5999
 frames=[pd.read_csv(f,usecols=['item_id']+c).set_index('item_id').loc[ids,c] for f,c in zip(SOURCES[:2],[BASE,STAT])];raw=np.concatenate([f.to_numpy(float) for f in frames],axis=1);assert raw.shape==(8964,36)
 x,median,scale,raw_iqr=fit_transform(raw,fit)
 cached=np.load(SOURCES[2],mmap_mode='r');vectors=np.empty((len(ids),cached.shape[-1]),np.float32)
 for i in range(0,len(ids),256):vectors[i:i+256]=cached[i:i+256].mean(1)
 norm=np.linalg.norm(vectors,axis=1,keepdims=True);assert np.isfinite(vectors).all() and (norm>0).all();vectors/=norm
 nn=[];cos=[];self_ref=pd.Index(ids[fit]).get_indexer(ids)
 for i in range(0,len(ids),256):
  sim=vectors[i:i+256]@vectors[fit].T;selfidx=self_ref[i:i+256];rows=np.flatnonzero(selfidx>=0);sim[rows,selfidx[rows]]=-np.inf
  top=np.argsort(-sim,axis=1,kind='stable')[:,:15];nn.append(top);cos.append(np.take_along_axis(sim,top,axis=1))
 nn=np.concatenate(nn).astype(np.int32);cos=np.concatenate(cos);features=relative(x,fit[nn],scale)
 assert not np.any(ids[:,None]==ids[fit[nn]]) and np.isin(folds[fit[nn]],[0,2]).all();assert np.isfinite(features).all() and features.shape==(8964,108)
 names=np.array([f'{prefix}__{s}' for prefix in ['relative_delta','relative_iqr','relative_percentile'] for s in NAMES])
 # Independent smaller-batch replay of a mixed subset checks top15, self exclusion and reproducibility.
 checks=np.array([0,1,42,1000,3000,5960,8000,8963]);sim=vectors[checks]@vectors[fit].T
 for j,i in enumerate(checks):
  if self_ref[i]>=0:sim[j,self_ref[i]]=-np.inf
 assert np.array_equal(np.argsort(-sim,axis=1,kind='stable')[:,:15],nn[checks])
 np.savez_compressed(P/'features.npz',item_id=ids,ids=ids,features=features,feature_names=names,source_feature_names=np.array(NAMES),fold=folds,reference_ids=ids[fit],neighbor_indices=nn,neighbor_cosines=cos,fit_median=median,fit_iqr=scale,fit_raw_iqr=raw_iqr)
 pd.DataFrame({'source_feature':NAMES,'reference_median':median,'reference_raw_iqr':raw_iqr,'reference_scale':scale,'nonfinite_reference':(~np.isfinite(raw[fit])).sum(0),'nonfinite_all':(~np.isfinite(raw)).sum(0),'max_abs_delta':np.abs(features[:,:36]).max(0)}).to_csv(P/'column_audit.csv',index=False)
 config={'source_columns':{'base':BASE,'stat':STAT},'query_count':8964,'reference_folds':[0,2],'held_fold':1,'k':15,'batch_size':256,'threads':2,'normalization':'raw six-view mean then L2','self_exclusion':'mask exact item_id before stable sort','nonfinite':'reference-only per-column median; all-reference-missing fallback0','scale':'IQR of median-imputed reference; <=1e-12 fallback1','features':'3 blocks: (query-neighbor median)/reference IQR; neighbor IQR/reference IQR; (count<query + .5 count=query)/15','clipping':None,'labels_read':False}
 (P/'config.json').write_text(json.dumps(config,indent=2)+'\n')
 result={'rows':8964,'columns':108,'source_columns':36,'reference_rows':5999,'query_fold1_rows':int((folds==1).sum()),'self_neighbor_count':int((ids[:,None]==ids[fit[nn]]).sum()),'fold1_reference_count':int((folds[fit]==1).sum()),'finite_features':bool(np.isfinite(features).all()),'missing_input_values':int((~np.isfinite(raw)).sum()),'zero_iqr_columns':[NAMES[j] for j in np.flatnonzero(raw_iqr<=1e-12)],'delta_abs_max':float(np.abs(features[:,:36]).max()),'neighbor_cosine_min':float(cos.min()),'neighbor_cosine_median':float(np.median(cos)),'sampled_recompute_exact':True,'seconds':time.monotonic()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'training':False,'gpu':False,'source_hashes':{s:digest(s) for s in SOURCES+[str(P/'build.py')]},'features_sha256':digest(P/'features.npz')}
 (P/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
