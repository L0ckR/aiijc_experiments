"""Cross-fitted convex raw-probability simplex weights; production quality stays fixed."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import argparse,json,hashlib,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import f1_score,average_precision_score
sys.path.insert(0,str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_thresholds
from scripts.evaluate_image_candidate import calibration_splits

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bce_objective_gradient(x,y,w):
 raw=x@w;eps=1e-7;p=np.clip(raw,eps,1-eps);loss=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p));active=(raw>eps)&(raw<1-eps);grad=x.T@(((p-y)/(p*(1-p)))*active)/len(y);return loss,grad

def simplex_fit(x,y):
 x=np.asarray(x,np.float64);y=np.asarray(y,np.float64);n=x.shape[1];start=np.array([.45,.45,.1]+([0.] if n==4 else []))
 def fun(w):
  return bce_objective_gradient(x,y,w)
 fit=minimize(fun,start,jac=True,method='SLSQP',bounds=[(0,1)]*n,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)}],options={'maxiter':1000,'ftol':1e-10})
 if not fit.success or abs(fit.x.sum()-1)>1e-7 or fit.x.min() < -1e-7:raise ValueError('Simplex convergence failed: '+str(fit.message))
 w=np.maximum(fit.x,0);w/=w.sum();return w,{'objective_bce':float(fun(w)[0]),'iterations':int(fit.nit),'success':True}
def load(path,ids):
 a=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id');cols=['p_'+x for x in TARGET_COLUMNS]
 if not a.index.is_unique or list(a.columns)!=cols or not set(ids)<=set(a.index):raise ValueError('Source ID/column mismatch')
 p=a.loc[ids,cols].to_numpy(np.float64)
 if not np.isfinite(p).all() or p.min()<0 or p.max()>1:raise ValueError('Probability range')
 return p

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();c=json.loads(Path(args.config).read_text());out=Path(c['output']);start=time.monotonic()
 if (out/'results.json').exists() or (out/'predictions.npz').exists():raise FileExistsError('Fresh output required')
 out.mkdir(exist_ok=True,parents=True);paths=[args.config,__file__,'src/metrics.py','scripts/evaluate_image_candidate.py',c['labels'],c['folds'],c['production'],c['text_predictions'],c['validation_source_config']]+c['sources'];hashes={p:sha(p) for p in paths}
 declared=json.loads(Path(c['validation_source_config']).read_text())['validation_sources'];assert declared==c['sources']
 labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id');assert labels.index.is_unique and folds.index.is_unique;ids=labels.index[folds.loc[labels.index,'fold']==0];assert len(ids)==3003;y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float64);assert np.isin(y,[0,1]).all()
 raw=np.stack([load(p,ids) for p in c['sources']],axis=-1);fixed=raw@np.array([.45,.45,.1]);z=np.load(c['production']);zi=pd.Index(z['item_id'].astype(str));assert zi.is_unique and set(zi)==set(ids);prod=z['prediction'][zi.get_indexer(ids)];assert prod.shape==(3003,11) and np.isin(prod,[0,1]).all()
 text=np.load(c['text_predictions']);ti=pd.Index(text['item_id'].astype(str));assert ti.is_unique and set(ids)<=set(ti);tx=ti.get_indexer(ids);splits=calibration_splits(y);replay=prod.copy();coverage=np.zeros(3003,int);split_saved={};fits=[]
 for k,(fit,held) in enumerate(splits):
  assert not set(fit)&set(held);coverage[held]+=1;th=optimize_thresholds(y[fit,:10],fixed[fit,:10]);replay[held,:10]=fixed[held,:10]>=th;split_saved[f'fit_{k}']=ids.to_numpy(str)[fit];split_saved[f'held_{k}']=ids.to_numpy(str)[held]
 if not np.all(coverage==1) or not np.array_equal(replay,prod):raise ValueError('Actual production zero replay failed')
 bm=competition_score(y,prod)
 if abs(bm['score']-c['expected_production_score'])>1e-10:raise ValueError('Production metric replay failed')
 saved={'item_id':ids.to_numpy(str),'y':y,'production_binary':prod,'production_raw':fixed};apred=fixed.copy();abin=prod.copy();learned={}
 for k,(fit,held) in enumerate(splits):
  for j,label in enumerate(TARGET_COLUMNS[:10]):
   w,meta=simplex_fit(raw[fit,j],y[fit,j]);cal=raw[fit,j]@w;p=raw[held,j]@w;t=float(optimize_thresholds(y[fit,j:j+1],cal[:,None])[0]);apred[held,j]=p;abin[held,j]=p>=t;learned[k,j]=(w,t);fits.append({'arm':'simplex3','partition':k,'label':label,'sources':['siglip','dino','stat'],'weights':w.tolist(),'threshold':t,'fit_rows':len(fit),'held_rows':len(held),**meta})
 saved['simplex3_raw']=apred;saved['simplex3_binary']=abin;arms=[('simplex3',None,apred,abin)]
 for seed in c['seeds']:
  tp=text[f'text_p_{seed}'][tx];assert tp.shape==(3003,11) and np.isfinite(tp).all();p=apred.copy();b=abin.copy()
  for k,(fit,held) in enumerate(splits):
   for label in c['text_labels']:
    j=TARGET_COLUMNS.index(label);x=np.column_stack([raw[:,j],tp[:,j]]);w,meta=simplex_fit(x[fit],y[fit,j]);cal=x[fit]@w;ph=x[held]@w;t=float(optimize_thresholds(y[fit,j:j+1],cal[:,None])[0]);p[held,j]=ph;b[held,j]=ph>=t;fits.append({'arm':'simplex4_text','seed':seed,'partition':k,'label':label,'sources':['siglip','dino','stat','text'],'weights':w.tolist(),'threshold':t,'fit_rows':len(fit),'held_rows':len(held),**meta})
  assert np.array_equal(b[:,-1],prod[:,-1]);unchanged=[j for j,label in enumerate(TARGET_COLUMNS) if label not in c['text_labels']];assert np.array_equal(b[:,unchanged],abin[:,unchanged]);saved[f'simplex4_text_raw_{seed}']=p;saved[f'simplex4_text_binary_{seed}']=b;arms.append(('simplex4_text',seed,p,b))
 records=[];support=y[:,:10].sum(0)
 for arm,seed,p,b in arms:
  assert np.array_equal(b[:,-1],prod[:,-1]);met=competition_score(y,b);per={}
  for j,label in enumerate(TARGET_COLUMNS[:10]):
   f=float(f1_score(y[:,j],b[:,j],zero_division=0));bf=float(f1_score(y[:,j],prod[:,j],zero_division=0));per[label]={'f1':f,'baseline_f1':bf,'ap':float(average_precision_score(y[:,j],p[:,j])),'baseline_ap':float(average_precision_score(y[:,j],fixed[:,j])),'contribution_delta':float(10*support[j]/support.sum()*(f-bf))}
  rng=np.random.default_rng(c['bootstrap_seed']);draw=[]
  for _ in range(c['bootstrap_draws']):
   ix=rng.integers(0,len(y),len(y));draw.append(competition_score(y[ix],b[ix])['score']-competition_score(y[ix],prod[ix])['score'])
  records.append({'arm':arm,'seed':seed,'metrics':met,'delta':met['score']-bm['score'],'quality_exact':True,'per_label':per,'paired_bootstrap95':np.quantile(draw,[.025,.975]).tolist()})
 assert hashes=={p:sha(p) for p in paths};np.savez_compressed(out/'predictions.npz',**saved);np.savez_compressed(out/'splits.npz',**split_saved);r={'status':'completed','rows':3003,'baseline_metrics':bm,'zero_replay_exact':True,'records':records,'fits':fits,'source_sha256':hashes,'seconds':time.monotonic()-start,'note':'Reused fold0 development. BCE weights and thresholds fittedonlycomplementary2/3;held1/3 predictions pooledonce. Qualitysavedproductionexact. Simplex3computedonce(no seeddependence),text42/43notindependentdatasets. NoHPO,testexportorLBupload.'};(out/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'records':[{k:v for k,v in x.items() if k!='per_label'} for x in records],'seconds':r['seconds']}))
if __name__=='__main__':main()
