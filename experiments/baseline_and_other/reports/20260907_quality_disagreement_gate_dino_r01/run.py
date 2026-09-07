import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='3'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from src.metrics import competition_score

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lg(x):x=np.clip(x,1e-5,1-1e-5);return np.log(x/(1-x))
def choose(y,base,gate,prob):
 best=(f1_score(y,base),True,None,base.copy())
 for t in np.unique(prob[gate]):
  z=base.copy();z[gate]=prob[gate]>=t;score=f1_score(y,z)
  if score>best[0]:best=(score,False,float(t),z)
 return best
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cfg=json.load(open(a.config));D=Path(cfg['output']);started=time.monotonic()
 def check():
  if time.monotonic()-started>cfg['deadline_seconds']:raise TimeoutError('600s deadline')
 rz=np.load(cfg['r02_predictions']);sp=np.load(cfg['r02_splits']);ids=rz['item_id'].astype(str);y=rz['y'].astype(np.int8)
 qs=[]
 for path in cfg['quality_sources']:
  d=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id');qs.append(d.loc[ids,'p_OUTPUT:quality'].to_numpy(float))
 q=np.stack(qs,1);di=pd.read_csv(cfg['dino_ids'],dtype={'item_id':str});raw=np.load(cfg['dino_cache'],mmap_mode='r');order=pd.Series(np.arange(len(di)),index=di.item_id).loc[ids].to_numpy();v=np.asarray(raw[order],dtype=np.float32);dv=np.concatenate([v.mean(1),v.std(1),v.min(1),v.max(1)],1);del v
 outpred={};records=[]
 for seed in cfg['seeds']:
  baseline=rz[f'same_label_7source_s{seed}'].copy();outpred[f'baseline_s{seed}']=baseline
  for arm in ['quality7','quality7_dino']:outpred[f'{arm}_s{seed}']=baseline.copy()
  for outer in range(3):
   fit=sp[f'o{outer}_s{seed}_fit'];cal=sp[f'o{outer}_s{seed}_cal'];held=sp[f'o{outer}_s{seed}_held'];cut=float(np.quantile(q[fit].std(1),cfg['gate_fit_quantile']))
   gf=q[fit].std(1)>=cut;gc=q[cal].std(1)>=cut;gh=q[held].std(1)>=cut
   for arm in ['quality7','quality7_dino']:
    check();xf=lg(q[fit]);xc=lg(q[cal]);xh=lg(q[held])
    if arm=='quality7_dino':xf=np.c_[xf,dv[fit]];xc=np.c_[xc,dv[cal]];xh=np.c_[xh,dv[held]]
    sc=StandardScaler().fit(xf);xf=sc.transform(xf);xc=sc.transform(xc);xh=sc.transform(xh)
    if arm=='quality7_dino':
     scale=1/np.sqrt(dv.shape[1]);xf[:,7:]*=scale;xc[:,7:]*=scale;xh[:,7:]*=scale
    m=LogisticRegression(C=.1,max_iter=2000,random_state=seed).fit(xf,y[fit,-1]);pc=m.predict_proba(xc)[:,1];ph=m.predict_proba(xh)[:,1]
    selected,leave,t,zc=choose(y[cal,-1],baseline[cal,-1].astype(bool),gc,pc);zh=baseline[held,-1].astype(bool).copy()
    if not leave:zh[gh]=ph[gh]>=t
    outpred[f'{arm}_s{seed}'][held,-1]=zh
    records.append({'seed':seed,'outer':outer,'arm':arm,'fit':len(fit),'cal':len(cal),'held':len(held),'gate_cutoff':cut,'gate_fit':int(gf.sum()),'gate_cal':int(gc.sum()),'gate_held':int(gh.sum()),'leave_baseline_selected':leave,'threshold':t,'cal_quality_f1':selected,'held_quality_f1':float(f1_score(y[held,-1],zh)),'held_fp_delta':int(((zh==1)&(y[held,-1]==0)).sum()-((baseline[held,-1]==1)&(y[held,-1]==0)).sum()),'held_fn_delta':int(((zh==0)&(y[held,-1]==1)).sum()-((baseline[held,-1]==0)&(y[held,-1]==1)).sum())})
    del xf,xc,xh,sc,m;check()
 summary=[];rng=np.random.default_rng(907)
 for seed in cfg['seeds']:
  base=outpred[f'baseline_s{seed}'];bm=competition_score(y,base)
  summary.append({'seed':seed,'arm':'baseline','metrics':bm})
  for arm in ['quality7','quality7_dino']:
   z=outpred[f'{arm}_s{seed}'];met=competition_score(y,z);ds=[]
   for _ in range(1000):
    ix=rng.integers(0,len(y),len(y));ds.append(competition_score(y[ix],z[ix])['score']-competition_score(y[ix],base[ix])['score'])
   summary.append({'seed':seed,'arm':arm,'metrics':met,'delta_quality_f1':met['quality_f1']-bm['quality_f1'],'delta_score':met['score']-bm['score'],'changed_quality_rows':int((z[:,-1]!=base[:,-1]).sum()),'conditional_bootstrap95':np.quantile(ds,[.025,.975]).tolist()})
 np.savez_compressed(D/'predictions.npz',item_id=ids,y=y,**outpred)
 result={'status':'completed','summary':summary,'per_partition':records,'baseline_basis':{'source':cfg['r02_predictions'],'keys':['same_label_7source_s42','same_label_7source_s43'],'defects_unchanged_exact':True},'source_sha256':{p:sha(p) for p in [cfg['r02_predictions'],cfg['r02_splits'],cfg['dino_cache'],cfg['dino_ids'],*cfg['quality_sources']]},'seconds':time.monotonic()-started,'held_selection':'none; arms and settings fixed before run'}
 (D/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
