"""Predeclared L2-logistic low-capacity control, no hyperparameter search."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='3'
import sys,json,time,hashlib,warnings
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path.cwd()))
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency
from src.config import TARGET_COLUMNS
sys.path.insert(0,str(Path.cwd()/'experiments/image_backbones/reports/20260907_vlm_semantic_head_screen_r01'))
from train import validate_cache

def main():
 out=Path(__file__).resolve().parent
 if (out/'results.json').exists():raise FileExistsError('Refuse overwrite')
 data=np.load('reports/single19_sam_package/data.npz');ids=data['ids'];y=data['y'];g=data['g'];tr=np.arange(1553);cal=np.arange(1553,2053);sc=np.arange(2053,3074)
 manifest=json.loads(Path('reports/single19_metric_rank_control/manifest.json').read_text());assert ids.tolist()==sum([manifest['parts'][x]['ids'] for x in ['train','calibration','screen']],[])
 raw,meta=validate_cache(Path('data/qwen2_vl_semantic_screen_r01'),ids,'features.npy','ids.csv')
 x=np.concatenate([raw.reshape(len(ids),-1),g],1);mean=x[tr].mean(0);std=x[tr].std(0).clip(1e-5);x=((x-mean)/std).astype(np.float64)
 models=[];p=[];notes=[];start=time.monotonic()
 with threadpool_limits(limits=3):
  for j,label in enumerate(TARGET_COLUMNS):
   model=LogisticRegression(C=.01,max_iter=1000,solver='lbfgs',random_state=42)
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always',ConvergenceWarning);model.fit(x[tr],y[tr,j])
   notes.extend([str(w.message) for w in caught]);models.append(model);p.append(model.predict_proba(x[np.r_[cal,sc]])[:,1]);print(json.dumps({'label':label,'iterations':model.n_iter_.tolist(),'seconds':time.monotonic()-start}),flush=True)
 p=np.stack(p,axis=1);alpha,rule,t,_=optimize_quality_blend(y[cal],p[:500]);binary=enforce_quality_consistency(p[500:],alpha,rule)>=t
 result={'metrics':competition_score(y[sc],binary),'ap':{k:float(average_precision_score(y[sc,j],p[500:,j])) for j,k in enumerate(TARGET_COLUMNS)},'seconds':time.monotonic()-start,'C':.01,'max_iter':1000,'class_weight':None,'dimension':x.shape[1],'convergence_warnings':notes,'selection':'one predeclared regularization, no search; training-only standardization; cal500 threshold/rule; reused screen1021'}
 np.savez_compressed(out/'predictions.npz',ids=ids[1553:],labels=y[1553:],probabilities=p,alpha=alpha,rule=rule,thresholds=t)
 target=Path('experiments/image_backbones/models')/out.name;target.mkdir(parents=True,exist_ok=True);joblib.dump({'models':models,'mean':mean,'std':std,'alpha':alpha,'rule':rule,'thresholds':t},target/'model.joblib')
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
