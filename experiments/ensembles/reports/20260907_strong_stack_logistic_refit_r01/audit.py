import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np,pandas as pd,joblib
from src.config import TARGET_COLUMNS, SUBMISSION_COLUMNS
from src.metrics import optimize_quality_blend,enforce_quality_consistency
P=Path(__file__).resolve().parent;cfg=json.loads((P/'config.json').read_text());labels=pd.read_csv(cfg['labels']).set_index('item_id');ids=labels.index;testids=pd.read_csv(cfg['test_ids']).item_id;probs=pd.read_csv(P/'probabilities.csv').set_index('item_id');submission=pd.read_csv(P/'submission.csv').set_index('item_id');assert probs.index.tolist()==submission.index.tolist()==testids.tolist();assert submission.columns.tolist()==SUBMISSION_COLUMNS;assert np.isin(submission.to_numpy(),[0,1]).all()
def load(paths,ids):
 p=np.stack([pd.read_csv(s).set_index('item_id').loc[ids,['p_'+c for c in TARGET_COLUMNS]].to_numpy() for s in paths],2);q=np.clip(p,1e-5,1-1e-5);return np.log(q/(1-q))
x=load(cfg['train_sources'],ids);xt=load(cfg['test_sources'],testids);replay=np.empty((669,11))
for j,target in enumerate(TARGET_COLUMNS):
 m=joblib.load(Path(cfg['models'])/f'target_{j:02d}.joblib');np.testing.assert_allclose(m[0].mean_,x[:,j,:].mean(0),rtol=1e-12,atol=1e-12);assert m[0].n_samples_seen_==8964 and m[-1].C==.1;replay[:,j]=m.predict_proba(xt[:,j,:])[:,1]
np.testing.assert_allclose(replay,probs.to_numpy(),rtol=0,atol=1e-15)
raw=np.load(cfg['meta_oof_raw']);splits=np.load(cfg['meta_oof_splits']);saved=np.load(P/'meta_oof_calibration.npz');np.testing.assert_array_equal(saved['item_id'],ids.to_numpy());y=labels[TARGET_COLUMNS].to_numpy();np.testing.assert_array_equal(saved['y'],y);parts=[]
for seed in [42,43]:
 values=np.empty((8964,11));coverage=np.zeros(8964,int)
 for outer in range(3):
  held=splits[f'o{outer}_s{seed}_held'];values[held]=raw[f'logistic_same_label_s{seed}_o{outer}_held'];coverage[held]+=1
 assert (coverage==1).all();np.testing.assert_array_equal(values,saved[f's{seed}']);parts.append(values)
mean=(parts[0]+parts[1])/2;np.testing.assert_array_equal(mean,saved['mean']);alpha,rule,t,_=optimize_quality_blend(y,mean);recipe=json.loads((P/'calibration.json').read_text());assert alpha==recipe['alpha'] and rule==recipe['rule'];np.testing.assert_array_equal(t,np.array(recipe['thresholds'],np.float32));np.testing.assert_array_equal(enforce_quality_consistency(replay,alpha,rule)>=t,submission.to_numpy())
best=pd.read_csv(cfg['best_submission_comparator']).set_index('item_id');assert set(best.index)==set(testids);best=best.loc[testids,SUBMISSION_COLUMNS];difference=submission.to_numpy()!=best.to_numpy();result={'status':'PASS','fit_rows':8964,'test_rows':669,'models_reloaded':11,'fit_scaler_stats_verified':True,'held_raw_reconstruction_both_seeds_exact':True,'calibration_reoptimized_exact':True,'submission_replayed_exact':True,'test_ids_and_target_order_exact':True,'binary_contract':True,'best_comparator':cfg['best_submission_comparator'],'different_cells_vs_best':int(difference.sum()),'different_objects_vs_best':int(difference.any(1).sum()),'different_cells_per_target':{c:int(difference[:,j].sum()) for j,c in enumerate(TARGET_COLUMNS)},'submission_sha256':hashlib.sha256((P/'submission.csv').read_bytes()).hexdigest(),'tests_passed':3,'independent_performance_claim':None};(P/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
