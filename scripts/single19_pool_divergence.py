"""CPU diagnostic only; immutable OOF snapshots, existing crosscal protocol."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score,f1_score
from src.config import TARGET_COLUMNS
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
from scripts.evaluate_image_candidate import calibration_splits,load_predictions

def logit(p):
 p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p))
def main():
 out=Path('reports/single19_pool_divergence');out.mkdir(exist_ok=False)
 labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');folds=pd.read_csv('models/folds.csv').set_index('item_id').loc[labels.index,'fold'];report={}
 paths={0:('models_siglip2_metric_finetune_v1/oof_image_fold_0.csv','reports/single19_pool_fold0_preliminary_independent/oof_image_fold_0.csv'),1:('reports/single19_metric_fold1_epoch1/oof_image_fold_1.csv','reports/single19_pool_fold1_independent/oof_image_fold_1.csv')}
 for fold,pair in paths.items():
  ids=labels.index[folds==fold];y=labels.loc[ids,TARGET_COLUMNS].to_numpy();splits=calibration_splits(y);probs=[load_predictions(path,ids) for path in pair];records=[]
  result={'rows':len(ids),'control_caveat':'historical best-of3 vs candidate epoch1; exact epoch1 replay pending' if fold==0 else 'matched epoch1/horizon3','files':{path:hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in pair},'prevalence':{'validation':y.mean(0).tolist(),'training':labels.loc[folds!=fold,TARGET_COLUMNS].to_numpy().mean(0).tolist()}}
  for name,p in zip(('baseline','pool'),probs):
   predictions=np.zeros_like(y,dtype=bool);calibration=[]
   for fit,valid in splits:
    a,r,t,_=optimize_quality_blend(y[fit],p[fit]);predictions[valid]=enforce_quality_consistency(p[valid],a,r)>=t
    calibration.append({'alpha':a,'rule':r,'thresholds':t.tolist(),'fit_rows':len(fit),'eval_rows':len(valid)})
   per=[]
   for j,label in enumerate(TARGET_COLUMNS):
    z=logit(p[:,j]);per.append({'label':label,'ap':float(average_precision_score(y[:,j],p[:,j])),'f1':float(f1_score(y[:,j],predictions[:,j],zero_division=0)),'mean_probability':float(p[:,j].mean()),'logit_mean':float(z.mean()),'positive_logit_mean':float(z[y[:,j]==1].mean()),'negative_logit_mean':float(z[y[:,j]==0].mean()),'predicted_positive_rate':float(predictions[:,j].mean()),'fp':int(((predictions[:,j]==1)&(y[:,j]==0)).sum()),'fn':int(((predictions[:,j]==0)&(y[:,j]==1)).sum())})
   records.append({'model':name,'metrics':competition_score(y,predictions),'per_label':per,'calibration':calibration})
  result['models']=records;result['delta']=[]
  for j,label in enumerate(TARGET_COLUMNS):
   a,b=records[0]['per_label'][j],records[1]['per_label'][j]
   result['delta'].append({'label':label,**{key:b[key]-a[key] for key in ('ap','f1','logit_mean','positive_logit_mean','negative_logit_mean','mean_probability','predicted_positive_rate','fp','fn')},'probability_rank_correlation':float(spearmanr(probs[0][:,j],probs[1][:,j]).statistic),'mean_abs_logit_change':float(np.abs(logit(probs[1][:,j])-logit(probs[0][:,j])).mean()),'threshold_deltas':[records[1]['calibration'][k]['thresholds'][j]-records[0]['calibration'][k]['thresholds'][j] for k in range(3)]})
  result['score_delta']=records[1]['metrics']['score']-records[0]['metrics']['score'];report[str(fold)]=result
 report['labels']=TARGET_COLUMNS;report['method']='Reproduce existing three-way crosscal random_state2026; no new selection/grid. Raw probability logits are inverse sigmoid of saved outputs, not replayed model preactivations.'
 (out/'diagnostic.json').write_text(json.dumps(report,indent=2))
 for f in ('0','1'):
  r=report[f];print(json.dumps({'fold':f,'score_delta':r['score_delta'],'quality':r['delta'][-1],'alphas':[[k['alpha'] for k in m['calibration']] for m in r['models']],'rules':[[k['rule'] for k in m['calibration']] for m in r['models']]}),flush=True)
 print('prevalence_max_abs_difference',float(np.abs(np.array(report['0']['prevalence']['validation'])-report['1']['prevalence']['validation']).max()))
if __name__=='__main__':main()
