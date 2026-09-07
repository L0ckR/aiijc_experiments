"""CPU-only decomposition under the existing cross-calibration protocol."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import json,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,average_precision_score
from src.config import TARGET_COLUMNS
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
from scripts.evaluate_image_candidate import calibration_splits
labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id');result={}
paths={'pool_fold1':'reports/single19_pool_fold1_independent/oof_image_fold_1.csv','cloud_flip_fold0':'outputs/single19_colab_ui_snapshots/20260906T165113_653107Z/oof_image_fold_0.csv'}
for name,path in paths.items():
 fold=int(name[-1]);ids=labels.index[folds.loc[labels.index,'fold']==fold];y=labels.loc[ids,TARGET_COLUMNS].to_numpy();frame=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id');assert frame.index.is_unique and set(frame.index)==set(ids);p=frame.loc[ids,['p_'+c for c in TARGET_COLUMNS]].to_numpy();pred=np.zeros_like(y,dtype=bool);thresholds=[]
 for fit,valid in calibration_splits(y):
  alpha,rule,t,_=optimize_quality_blend(y[fit],p[fit]);pred[valid]=enforce_quality_consistency(p[valid],alpha,rule)>=t;thresholds.append(t.tolist())
 metrics=competition_score(y,pred);support=y.sum(0);f1=f1_score(y,pred,average=None,zero_division=0);weights=np.r_[10*support[:-1]/support[:-1].sum(),10];rows=[]
 for j,label in enumerate(TARGET_COLUMNS):
  tp=int(((y[:,j]==1)&pred[:,j]).sum());fp=int(((y[:,j]==0)&pred[:,j]).sum());fn=int(((y[:,j]==1)&~pred[:,j]).sum())
  rows.append({'label':label,'support':int(support[j]),'f1':float(f1[j]),'score_deficit':float(weights[j]*(1-f1[j])),'tp':tp,'fp':fp,'fn':fn,'raw_ap':float(average_precision_score(y[:,j],p[:,j])),'calibration_thresholds':[t[j] for t in thresholds],'errors_over_tp':(fp+fn)/max(tp,1),'maximum_errors_at_current_tp_for_f1_095':float(2*tp*(1/.95-1))})
 result[name]={'path':path,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'rows':len(ids),'metrics':metrics,'score_deficit_quality':10*(1-metrics['quality_f1']),'score_deficit_defects':10*(1-metrics['artefacts_f1']),'perfect_quality_only_score':10*(1+metrics['artefacts_f1']),'perfect_defects_only_score':10*(1+metrics['quality_f1']),'labels':sorted(rows,key=lambda r:-r['score_deficit'])}
# Explicit fixed-calibration-only descriptive support for prioritization; no screen selection.
cal=json.loads(Path('reports/single19_metric_rank_control/manifest.json').read_text())['parts']['calibration']['ids'];p=pd.read_csv(paths['pool_fold1'],dtype={'item_id':str}).set_index('item_id').loc[cal,['p_'+c for c in TARGET_COLUMNS]].to_numpy();y=labels.loc[cal,TARGET_COLUMNS].to_numpy();alpha,rule,t,m=optimize_quality_blend(y,p);pred=enforce_quality_consistency(p,alpha,rule)>=t
result['fixed_calibration_only']={'rows':len(cal),'quality_fp':int(((y[:,-1]==0)&pred[:,-1]).sum()),'quality_fn':int(((y[:,-1]==1)&~pred[:,-1]).sum()),'label_ap':{c:float(average_precision_score(y[:,j],p[:,j])) for j,c in enumerate(TARGET_COLUMNS)},'note':'Diagnostic only; no new threshold grid, model training, parameter choice, or score claim. Same historical calibration500, no screen labels used to choose a setting.'}
out=Path('reports/single19_updated_f1_diagnosis.json');out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
