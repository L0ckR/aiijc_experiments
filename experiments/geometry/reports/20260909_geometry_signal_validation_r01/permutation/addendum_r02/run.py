import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from catboost import CatBoostClassifier
from src.stat_features import mesh_statistics
from src.tabular_pipeline import assemble,cleaned_geometry
from src.config import TARGET_COLUMNS
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);z=a.parse_args();c=json.load(open(z.config));out=Path(c['output'])
 if out.exists():raise FileExistsError(out)
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('hash '+p)
 ids=[x['item_id'] for x in json.load(open(c['fixed16_results']))['records']]
 frame,_,_=assemble(Path(c['data_root']),'train');baseframe=cleaned_geometry(frame).loc[ids].copy();statcols=set(pd.read_csv(Path(c['data_root'])/'train_stat_v1.csv',nrows=1).columns)-{'item_id','mesh_sha256','image_sha256'}
 rows0=[];rows1=[]
 for item in ids:
  with np.load(Path(c['mesh_dir'])/(item+'.npz'),allow_pickle=False) as d:v,f=d['vertices'],d['faces']
  q0=mesh_statistics(v,f,seed=c['seed']);rng=np.random.default_rng(c['seed']);perm=rng.permutation(len(v));inv=np.empty(len(v),int);inv[perm]=np.arange(len(v));q1=mesh_statistics(v[perm],inv[f[rng.permutation(len(f))]],seed=c['seed']);rows0.append(q0);rows1.append(q1)
 s0=pd.DataFrame(rows0,index=ids);s1=pd.DataFrame(rows1,index=ids);common=sorted(statcols&set(s0)&set(s1)&set(baseframe))
 def x(stat):
  q=frame.loc[ids].copy();q.loc[:,common]=stat.loc[:,common];return cleaned_geometry(q).loc[:,cols].replace([np.inf,-np.inf],np.nan).astype(float)
 prep=json.load(open(c['preprocessing']));cols=prep['cleaner_columns'];xa=baseframe.loc[:,cols].replace([np.inf,-np.inf],np.nan).astype(float);x0=x(s0);x1=x(s1)
 P=[]
 for xx in (xa,x0,x1):
  p=np.empty((len(ids),11));
  for j,t in enumerate(TARGET_COLUMNS):m=CatBoostClassifier();m.load_model(Path(c['models'])/(t.removeprefix('OUTPUT:')+'.cbm'));p[:,j]=m.predict_proba(xx)[:,1]
  P.append(p)
 d0=np.abs(P[1]-P[0]);d1=np.abs(P[2]-P[1]);delta=np.abs(s1[common]-s0[common]);top=[]
 for col in delta.max().sort_values(ascending=False).head(20).index:
  b=s0[col].to_numpy(float);dd=(s1[col]-s0[col]).to_numpy(float);top.append({'column':col,'max_abs':float(np.nanmax(abs(dd))),'median_abs':float(np.nanmedian(abs(dd))),'max_relative':float(np.nanmax(abs(dd)/np.maximum(abs(b),1e-12)))})
 out.mkdir(parents=True);np.savez_compressed(out/'vectors.npz',item_id=np.asarray(ids,dtype='U'),stat_columns=np.asarray(common,dtype='U'),base_stat=s0[common].to_numpy(float),permuted_stat=s1[common].to_numpy(float),assembled_probability=P[0],recomputed_base_probability=P[1],permuted_probability=P[2]);res={'status':'completed','rows':len(ids),'family':'stat-feature-family perturbation, not full raw pipeline replay','stat_columns_replaced':len(common),'assembled_vs_recomputed_base_prob_max_abs':float(d0.max()),'permutation_prob_max_abs_by_label':dict(zip(TARGET_COLUMNS,d1.max(0).tolist())),'permutation_prob_median_abs_by_label':dict(zip(TARGET_COLUMNS,np.median(d1,0).tolist())),'top_feature_changes':top,'source_sha256':{**c['input_sha256'],'runner':sha(__file__),'config':sha(z.config)}};(out/'results.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
