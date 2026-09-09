#!/usr/bin/env python3
"""Corrected descriptive OOF geometry/error associations: size-only partial ranks."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
from src.tabular_pipeline import assemble,cleaned_geometry
from src.config import TARGET_COLUMNS
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def raw(x,z):
 ok=np.isfinite(x)&np.isfinite(z)
 return float(spearmanr(x[ok],z[ok]).statistic) if ok.sum()>=20 and np.unique(x[ok]).size>1 and np.unique(z[ok]).size>1 else None
def partial(x,z,c):
 ok=np.isfinite(x)&np.isfinite(z)&np.isfinite(c).all(1)
 if ok.sum()<20 or np.unique(x[ok]).size<2 or np.unique(z[ok]).size<2:return None
 X=rankdata(x[ok]);Z=rankdata(z[ok]);C=np.c_[np.ones(ok.sum()),*[rankdata(c[ok,i]) for i in range(c.shape[1])]]
 xr=X-C@np.linalg.lstsq(C,X,rcond=None)[0];zr=Z-C@np.linalg.lstsq(C,Z,rcond=None)[0]
 return float(np.corrcoef(xr,zr)[0,1])
def main():
 a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True);a.add_argument('--nested',type=Path,default=Path('experiments/ensembles/reports/20260908_nested_seven_producers_r02/evaluation/predictions.npz'));a.add_argument('--data-root',type=Path,default=Path('data/AIC_data'));q=a.parse_args()
 if q.output.exists():raise FileExistsError(q.output)
 with np.load(q.nested,allow_pickle=False) as z:ids=z['item_id'].astype(str);y=z['labels'].astype('i1');fold=z['outer_fold'];b=z['stack7_binary'].astype('i1')
 f,_,_=assemble(q.data_root,'train');clean=cleaned_geometry(f).loc[ids];rawtab=pd.read_csv(q.data_root/'train_features.csv',dtype={'item_id':str}).set_index('item_id').loc[ids]
 controls=np.c_[rawtab['log_faces'].to_numpy(float),rawtab['log_vertices'].to_numpy(float),np.log1p(np.maximum(rawtab['surface_area'].to_numpy(float),0))]
 ev={'quality_true':y[:,10],'quality_fp':((b[:,10]==1)&(y[:,10]==0)).astype('i1'),'quality_fn':((b[:,10]==0)&(y[:,10]==1)).astype('i1')}
 ev.update({name:y[:,j] for j,name in enumerate(TARGET_COLUMNS[:10])})
 groups={}
 controls_set={'log_faces','log_vertices','surface_area'}
 for gn,t in {'raw87':rawtab.select_dtypes(include=[np.number]),'cleaned808':clean.select_dtypes(include=[np.number])}.items():
  rec=[]
  for n,s in t.items():
   if n in controls_set:continue
   x=s.replace([np.inf,-np.inf],np.nan).to_numpy(float);e={'feature':n,'missing_fraction':float((~np.isfinite(x)).mean()),'zero_fraction':float((np.isfinite(x)&(x==0)).mean()),'events':{}}
   for name,z in ev.items():e['events'][name]={'raw_spearman':raw(x,z),'size_partial_rank_correlation':partial(x,z,controls),'fold_raw_spearman':[raw(x[fold==k],z[fold==k]) for k in range(3)]}
   rec.append(e)
  groups[gn]=rec
 out={'schema':'descriptive_oof_geometry_associations_v2','rows':len(ids),'events':list(ev),'size_controls':['log_faces','log_vertices','log1p(surface_area)'],'groups':groups,'limitations':['Proper partial rank correlations residualize both feature and event ranks only against size controls. No label is a control.','Descriptive development-OOF analysis; not a feature-selection or causal result.'],'source_sha256':{'nested_predictions':sha(q.nested),'train_features':sha(q.data_root/'train_features.csv'),'train_topology':sha(q.data_root/'train_topology.csv'),'train_stat_v1':sha(q.data_root/'train_stat_v1.csv'),'runner':sha(__file__)}}
 q.output.parent.mkdir(parents=True,exist_ok=True);q.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
