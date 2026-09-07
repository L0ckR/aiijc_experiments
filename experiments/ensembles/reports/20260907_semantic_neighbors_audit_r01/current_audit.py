import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
OUT=Path(__file__).resolve().parent
SOURCE=Path('experiments/ensembles/reports/20260907_current_full_stacking_fold0_r01/predictions.npz')
def metrics(y,p):
 return {'n':len(y),'positive_prevalence':float(np.mean(y)),'auroc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,'average_precision':float(average_precision_score(y,p)) if np.any(y) else None}
def main():
 labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');targets=[c for c in labels if c.startswith('OUTPUT:')];folds=pd.read_csv('experiments/baseline_and_other/models/models/folds.csv').set_index('item_id');z=np.load(SOURCE);ids=z['item_id'];y=labels.loc[ids,targets].to_numpy(int);assert np.array_equal(y,z['y']);q=targets.index('OUTPUT:quality');out={'baseline_source':str(SOURCE),'baseline_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'diagnostic_only':True,'encoders':{}}
 for encoder in ['siglip','dino']:
  table=pd.read_csv(OUT/f'{encoder}_queries.csv').set_index('item_id').loc[ids];nn=np.load(OUT/f'{encoder}_neighbors.npz');assert np.array_equal(nn['query_ids'],ids);assert not set(ids)&set(nn['train_ids']);assert (folds.loc[ids,'fold']==0).all() and folds.loc[nn['train_ids'],'fold'].isin([1,2]).all();assert np.array_equal(table.quality,y[:,q]);r={'quality_fraction_predicts_quality':{},'seeds':{}}
  for k in [1,5,15]:r['quality_fraction_predicts_quality'][str(k)]=metrics(y[:,q],table[f'quality_knn{k}_positive_fraction'].to_numpy())
  for seed in [42,43]:
   pred=z[f'baseline_s{seed}'][:,q];error=pred!=y[:,q];groups={'quality_FP':error&(y[:,q]==0),'quality_TN':(~error)&(y[:,q]==0),'quality_FN':error&(y[:,q]==1),'quality_TP':(~error)&(y[:,q]==1)}
   for target in ['lowpoly','simple']:
    positive=y[:,targets.index('OUTPUT:'+target)]==1
    groups[target+'_positive_quality_error']=positive&error;groups[target+'_positive_quality_correct']=positive&~error
   summary={group:{'n':int(mask.sum()),**{c:float(table.loc[mask,c].mean()) for c in table if '_knn' in c or c=='nn1_cosine'}} for group,mask in groups.items()}
   predictor={}
   for k in [1,5,15]:
    fraction=table[f'quality_knn{k}_positive_fraction'].to_numpy();predictor[str(k)]={}
    for label in [0,1]:
     mask=y[:,q]==label;predictor[str(k)][f'error_within_true_quality_{label}']=metrics(error[mask],fraction[mask] if label==0 else 1-fraction[mask])
    # Feasible at inference: disagreement with BASELINE predicted class, no query truth in score.
    predictor[str(k)]['error_from_baseline_neighbor_disagreement']=metrics(error,np.where(pred==1,1-fraction,fraction))
    for prediction in [0,1]:
     mask=pred==prediction;predictor[str(k)][f'error_within_predicted_quality_{prediction}']=metrics(error[mask],fraction[mask] if prediction==0 else 1-fraction[mask])
   r['seeds'][str(seed)]={'groups':summary,'error_predictors':predictor};table[f'current_s{seed}_quality_error']=error
  table.reset_index().to_csv(OUT/f'{encoder}_current_queries.csv',index=False);out['encoders'][encoder]=r
 (OUT/'current_results.json').write_text(json.dumps(out,indent=2)+'\n')
 for encoder,r in out['encoders'].items():
  print(encoder,'quality knn5',r['quality_fraction_predicts_quality']['5'])
  for seed,s in r['seeds'].items():
   print('seed',seed,[(g,v['n'],round(v['quality_knn5_agreement'],4)) for g,v in s['groups'].items()]);print(json.dumps(s['error_predictors']['5']))
if __name__=='__main__':main()
