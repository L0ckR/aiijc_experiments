"""Bounded train-only near-duplicate audit; no label edits or model fitting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble,cleaned_geometry
from scripts.single19_cpu_duplicate_audit import grouped_f1_ceiling

def groups(n,pairs):
 parent=list(range(n))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,j in pairs:parent[find(int(j))]=find(int(i))
 return np.array([find(i) for i in range(n)])
def main():
 start=time.monotonic();out=Path('reports/single19_near_duplicate_audit');out.mkdir(exist_ok=False)
 manifest=Path('reports/siglip_quality_rank_control/manifest.json');ids=json.loads(manifest.read_text())['parts']['train']['ids'];assert len(ids)==1553 and len(set(ids))==1553
 labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');folds=pd.read_csv('models/folds.csv').set_index('item_id');assert (folds.loc[ids,'fold']==2).all();y=labels.loc[ids,TARGET_COLUMNS].to_numpy(int)
 hashfile=Path('reports/single19_cpu_duplicate_audit/input_hashes.csv');h=pd.read_csv(hashfile).set_index('item_id').loc[ids];assert h[['png_file','decoded_rgb','frozen_siglip_descriptor']].nunique().eq(1553).all()
 cid=pd.read_csv('data/siglip2_so400m384/train_ids.csv').item_id;idx=pd.Index(cid).get_indexer(ids);assert (idx>=0).all();x=np.array(np.load('data/siglip2_so400m384/train.npy',mmap_mode='r')[idx],dtype=np.float32);assert np.isfinite(x).all()
 x/=np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-12);flat=x.reshape(len(ids),-1)/np.sqrt(6);sim=flat@flat.T;np.fill_diagonal(sim,-1)
 frame,_,_=assemble(Path('data/AIC_data'),'train');selected=json.loads(Path('models_stat_v1/selection.json').read_text())['columns'];raw=cleaned_geometry(frame).loc[ids,selected];raw=raw.fillna(raw.median()).fillna(0).to_numpy(np.float32);std=raw.std(0).clip(1e-6);g=np.clip((raw-raw.mean(0))/std,-10,10);assert np.isfinite(g).all()
 settings=[('loose_visual',.98,.95,None),('strict_visual',.995,.99,None),('strict_visual_geometry',.995,.99,.1),('near_exact_visual_geometry',.999,.995,.05)];summaries={};allpairs=[]
 for name,average,minimum,geometry in settings:
  ii,jj=np.where(np.triu(sim>=average,1));accepted=[]
  for i,j in zip(ii,jj):
   view=(x[i]*x[j]).sum(-1);geo=float(np.sqrt(np.mean((g[i]-g[j])**2)))
   if float(view.min())<minimum or (geometry is not None and geo>geometry):continue
   accepted.append((int(i),int(j)));diff=y[i]!=y[j];allpairs.append({'setting':name,'id_a':ids[i],'id_b':ids[j],'average_view_cosine':float(sim[i,j]),'minimum_view_cosine':float(view.min()),'geometry_standardized_rms':geo,'conflicting_labels':[TARGET_COLUMNS[k] for k in np.flatnonzero(diff)]})
  membership=groups(len(ids),accepted);counts=np.bincount(membership);nonsingle=np.flatnonzero(counts>1);conflict=np.zeros(11,int)
  for group in nonsingle:
   yy=y[membership==group];conflict+=(yy.min(0)!=yy.max(0))
  summaries[name]={'average_view_cosine_min':average,'each_view_cosine_min':minimum,'geometry_rms_max':geometry,'edges':len(accepted),'groups':len(nonsingle),'grouped_rows':int(counts[nonsingle].sum()),'max_group_size':int(counts.max()),'conflicting_groups_by_label':dict(zip(TARGET_COLUMNS,conflict.tolist())),'forced_connected_component_prediction_ceiling':grouped_f1_ceiling(y,membership)}
  print(name,json.dumps(summaries[name]),flush=True)
 nearest_j=sim.argmax(1);nearest_values=sim.max(1);nearest_pairs=sorted({tuple(sorted((i,int(j)))) for i,j in enumerate(nearest_j)},key=lambda ij:-sim[ij])[:20]
 nearest=[{'id_a':ids[i],'id_b':ids[j],'average_view_cosine':float(sim[i,j]),'minimum_view_cosine':float((x[i]*x[j]).sum(-1).min()),'geometry_standardized_rms':float(np.sqrt(np.mean((g[i]-g[j])**2))),'conflicting_labels':[TARGET_COLUMNS[k] for k in np.flatnonzero(y[i]!=y[j])]} for i,j in nearest_pairs]
 consistency={'quality_positive_with_any_defect':int(((y[:,-1]==1)&(y[:,:-1].sum(1)>0)).sum()),'quality_negative_without_defects':int(((y[:,-1]==0)&(y[:,:-1].sum(1)==0)).sum()),'quality_positive':int(y[:,-1].sum()),'note':'Co-occurrence only; project does not require quality to equal absence of all defects, so these counts are not automatically label errors.'}
 r={'status':'complete','rows':1553,'original_fold':2,'thresholds_predeclared_before_label_comparison':True,'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'exact_hash_audit_reused_sha256':hashlib.sha256(hashfile.read_bytes()).hexdigest(),'exact_visual_duplicates':0,'full_input_exact_duplicate_bound':20.,'geometry_columns':selected,'settings':summaries,'pairs':allpairs,'label_consistency':consistency,'nearest_neighbor_cosine_quantiles':dict(zip(['min','median','p95','max'],np.quantile(nearest_values,[0,.5,.95,1]).tolist())),'top20_nearest_pairs_descriptive_only':nearest,'seconds':time.monotonic()-start,'gpu':False,'training':False,'limitations':['Only fixed1553 training rows; no validation/calibration/test rows examined','Normalized frozen views may erase visible information; near similarity is not identity or proof of mislabelling','Geometry RMS describes selected cached statistics, not complete raw mesh equality','Connected-component ceilings apply only to forced identical predictions in those defined groups; they are NOT bounds on arbitrary single models','Existing exact hashes reused, not rerendered or rehashed all8964inputs again']};(out/'audit.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()
