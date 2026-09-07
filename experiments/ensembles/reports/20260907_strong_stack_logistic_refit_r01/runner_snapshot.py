"""Exploratory full-data same-label logistic stack; writes a separate candidate only."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,hashlib,time,sys,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from src.config import TARGET_COLUMNS, SUBMISSION_COLUMNS
from src.metrics import optimize_quality_blend,enforce_quality_consistency

def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_sources(paths,ids):
 columns=['p_'+c for c in TARGET_COLUMNS];arrays=[]
 for path in paths:
  df=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id')
  if not df.index.is_unique or set(df.index)!=set(ids):raise ValueError('Source ID contract')
  if list(df.columns)!=columns:raise ValueError('Source target order contract')
  a=df.loc[ids,columns].to_numpy(float)
  if not np.isfinite(a).all() or not ((a>=0)&(a<=1)).all():raise ValueError('Invalid probability')
  arrays.append(a)
 p=np.stack(arrays,axis=2);clipped=np.clip(p,1e-5,1-1e-5)
 return np.log(clipped/(1-clipped))
def reconstruct(raw,splits,seed,n):
 p=np.empty((n,11),float);seen=np.zeros(n,int)
 for outer in range(3):
  held=splits[f'o{outer}_s{seed}_held'];v=raw[f'logistic_same_label_s{seed}_o{outer}_held']
  if len(set(held))!=len(held) or not np.isin(held,np.arange(n)).all() or v.shape!=(len(held),11):raise ValueError('OOF partition contract')
  seen[held]+=1;p[held]=v
 if not (seen==1).all() or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('OOF coverage/probability contract')
 return p

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args();cfg=json.loads(Path(args.config).read_text());out=Path(cfg['output']);models=Path(cfg['models'])
 audit=json.loads(Path(cfg['audited_stack']).read_text())
 if audit.get('status','').lower()!='pass' or digest(cfg['audited_stack'])!=cfg['audit_sha256']:raise ValueError('Final stack audit gate failed')
 if (out/'results.json').exists() or models.exists():raise FileExistsError('Fresh run only')
 start=time.monotonic();labels=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id');ids=labels.index;testids=pd.read_csv(cfg['test_ids'],usecols=['item_id'],dtype={'item_id':str}).item_id.to_numpy(str)
 assert ids.is_unique and len(ids)==8964 and len(testids)==len(set(testids))==669;assert [c for c in labels.columns if c.startswith('OUTPUT:')]==TARGET_COLUMNS
 y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);x=load_sources(cfg['train_sources'],ids);xtest=load_sources(cfg['test_sources'],testids)
 raw=np.load(cfg['meta_oof_raw']);splits=np.load(cfg['meta_oof_splits']);np.testing.assert_array_equal(raw['item_id'],ids.to_numpy(str));np.testing.assert_array_equal(raw['y'],y)
 ps=[reconstruct(raw,splits,seed,len(ids)) for seed in [42,43]];average=.5*(ps[0]+ps[1]);alpha,rule,thresholds,_=optimize_quality_blend(y,average)
 # This is recipe calibration on all saved meta-OOF labels; do not report its resubstitution score as independent validation.
 recipe={'alpha':alpha,'rule':rule,'thresholds':thresholds.tolist(),'source':'mean of saved same-label held probabilities from seeds42/43, once per8964 row','score_claim':None}
 models.mkdir(parents=True);pred=np.zeros((669,11));model_files=[];model_rows=[]
 warnings.filterwarnings('error',category=ConvergenceWarning)
 for j,target in enumerate(TARGET_COLUMNS):
  model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1500,random_state=42));model.fit(x[:,j,:],y[:,j]);pred[:,j]=model.predict_proba(xtest[:,j,:])[:,1]
  path=models/f'target_{j:02d}.joblib';joblib.dump(model,path);model_files.append(str(path));model_rows.append({'target':target,'path':str(path),'feature_order':['siglip','dino','stat'],'coef':model[-1].coef_.tolist(),'intercept':model[-1].intercept_.tolist(),'n_iter':model[-1].n_iter_.tolist(),'sha256':digest(path)})
 binary=(enforce_quality_consistency(pred,alpha,rule)>=thresholds).astype(np.int8)
 assert binary.shape==(669,11) and np.isin(binary,[0,1]).all() and np.isfinite(pred).all()
 pd.DataFrame(pred,index=pd.Index(testids,name='item_id'),columns=['p_'+c for c in TARGET_COLUMNS]).to_csv(out/'probabilities.csv')
 pd.DataFrame(binary,index=pd.Index(testids,name='item_id'),columns=SUBMISSION_COLUMNS).to_csv(out/'submission.csv')
 np.savez_compressed(out/'meta_oof_calibration.npz',item_id=ids.to_numpy(str),y=y,s42=ps[0],s43=ps[1],mean=average)
 pd.DataFrame({'item_id':ids}).to_csv(out/'fit_ids.csv',index=False);pd.DataFrame({'item_id':testids}).to_csv(out/'test_ids.csv',index=False);(out/'calibration.json').write_text(json.dumps(recipe,indent=2)+'\n')
 files=cfg['train_sources']+cfg['test_sources']+[cfg[k] for k in ['labels','test_ids','audited_stack','meta_oof_raw','meta_oof_splits']]+[args.config,__file__]
 result={'status':'completed_exploratory_refit','train_rows':8964,'test_rows':669,'model_count':11,'models':model_rows,'source_order':['siglip','dino','stat'],'target_order':TARGET_COLUMNS,'calibration':recipe,'independent_validation_score':None,'leaderboard_score':None,'test_positive_counts':{c:int(binary[:,j].sum()) for j,c in enumerate(TARGET_COLUMNS)},'seconds':time.monotonic()-start,'threads':2,'gpu':False,'auto_submitted':False,'source_sha256':{p:digest(p) for p in files},'submission_sha256':digest(out/'submission.csv'),'probabilities_sha256':digest(out/'probabilities.csv'),'limitation':'Exploratory recipe fit; prior pooled deltas+.038608/+.053191 have CIs including0, no confirmedGO. SigLIP fine inferenceepoch1 versus OOFselected1/2/2. Allheadselected3 and DINO fine3 match fullrefit.'}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['models','source_sha256','calibration']},indent=2))
if __name__=='__main__':main()
