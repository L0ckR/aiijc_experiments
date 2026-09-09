"""Post-refit error budget on the frozen nested stack7 outer-held predictions."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from src.calibration_thresholds import optimize_f1_thresholds
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def qfit(y,p):
 best=None
 for rule in ('product','max'):
  for alpha in np.linspace(0,1,21):
   score=enforce_quality_consistency(p,float(alpha),rule)[:,-1]
   threshold=float(optimize_f1_thresholds(y[:,None],score[:,None])[0]); pred=score>=threshold
   tp=np.sum((y==1)&pred); fp=np.sum((y==0)&pred); fn=np.sum((y==1)&~pred)
   f=0 if 2*tp+fp+fn==0 else 2*tp/(2*tp+fp+fn)
   row=(float(f),-float(alpha),rule,threshold,float(alpha))
   if best is None or row[:3]>best[:3]:best=row
 return {'rule':best[2],'threshold':best[3],'alpha':best[4]}

def qapply(p,r):
 return (enforce_quality_consistency(p,r['alpha'],r['rule'])[:,-1]>=r['threshold']).astype(np.int8)

def confusion(y,b):
 return {'tp':int(np.sum((y==1)&(b==1))),'fp':int(np.sum((y==0)&(b==1))),
         'fn':int(np.sum((y==1)&(b==0))),'tn':int(np.sum((y==0)&(b==0)))}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text())
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('pinned input changed: '+p)
 out=Path(c['output_dir']);out.mkdir(parents=True,exist_ok=False)
 with np.load(c['predictions'],allow_pickle=False) as z:
  ids=z['item_id'].astype(str); y=z['labels'].astype(np.int8); folds=z['outer_fold']; base=z['baseline3_binary']; stack=z['stack7_binary']
  alt=stack.copy(); recipes=[]
  for k in range(3):
   qcal=z[f'o{k}_stack7_cal_q']; qheld=z[f'o{k}_stack7_held_q']; held=np.flatnonzero(folds==k)
   # Labels are aligned through the canonical saved outer-held tensor; cal labels come from frozen split IDs.
   plan=json.loads(Path(c['splits']).read_text())['outer_splits'][k]
   frame=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id')
   yc=frame.loc[plan['cal_ids'],TARGET_COLUMNS[-1]].to_numpy(np.int8)
   r=qfit(yc,qcal); alt[held,-1]=qapply(qheld,r);recipes.append({'outer':k,**r})
 assert len(ids)==8964 and y.shape==base.shape==stack.shape==(8964,11)
 methods={'baseline3':base,'stack7':stack,'quality_cal_ablation':alt}; rows=[]; metrics={}
 _,_,_,support=precision_recall_fscore_support(y,stack,average=None,zero_division=0)
 total_def_support=int(support[:10].sum())
 for name,b in methods.items():
  _,_,f1,_=precision_recall_fscore_support(y,b,average=None,zero_division=0)
  metrics[name]={'score':competition_score(y,b),'quality_contribution':float(10*f1[-1]),
                 'defect_contribution':float(10*np.sum(f1[:10]*support[:10])/total_def_support)}
  for j,label in enumerate(TARGET_COLUMNS):
   rows.append({'method':name,'label':label,'support':int(support[j]),'f1':float(f1[j]),
                'score_contribution':float(10*f1[j] if j==10 else 10*f1[j]*support[j]/total_def_support),**confusion(y[:,j],b[:,j])})
 defect_count=y[:,:10].sum(1); q=y[:,-1]; qb=stack[:,-1]
 strata=[]
 for n in range(0,11):
  mask=defect_count==n
  if mask.any():strata.append({'true_defect_count':n,'rows':int(mask.sum()),'quality_fp':int(np.sum(mask&(q==0)&(qb==1))),
                               'quality_fn':int(np.sum(mask&(q==1)&(qb==0)))})
 bydef=[]
 for j,label in enumerate(TARGET_COLUMNS[:10]):
  mask=y[:,j]==1;bydef.append({'defect':label,'support':int(mask.sum()),'quality_fp':int(np.sum(mask&(q==0)&(qb==1))),
                               'quality_fn':int(np.sum(mask&(q==1)&(qb==0)))})
 transitions={'quality':{'baseline_wrong_stack_right':int(np.sum((base[:,-1]!=q)&(stack[:,-1]==q))),
                         'baseline_right_stack_wrong':int(np.sum((base[:,-1]==q)&(stack[:,-1]!=q)))},
              'all_cells':{'baseline_wrong_stack_right':int(np.sum((base!=y)&(stack==y))),
                           'baseline_right_stack_wrong':int(np.sum((base==y)&(stack!=y)))}}
 # Per-label perfect correction is an explicitly non-deployable upper bound, not an additive promised gain.
 oracle=[]
 for j,label in enumerate(TARGET_COLUMNS):
  fixed=stack.copy();fixed[:,j]=y[:,j]
  oracle.append({'label':label,'score_delta_if_perfect':float(competition_score(y,fixed)['score']-competition_score(y,stack)['score'])})
 pd.DataFrame(rows).to_csv(out/'per_label.csv',index=False)
 cases=pd.DataFrame({'item_id':ids,'outer_fold':folds,'true_quality':q,'pred_quality':qb,'true_defect_count':defect_count,
                    'baseline_quality':base[:,-1]})
 cases=cases[q!=qb].sort_values(['true_defect_count','item_id'],ascending=[False,True]);cases.to_csv(out/'topcases.csv',index=False)
 result={'status':'completed','rows':len(ids),'metrics':metrics,'quality_recipes':recipes,'transitions':transitions,
         'stack7_quality_confusion':confusion(q,qb),'quality_error_strata':strata,'quality_errors_by_true_defect':bydef,
         'nondeployable_perfect_label_upper_bounds':oracle,'config_sha256':sha(a.config),'runner_sha256':sha(__file__),
         'limitations':['All findings reuse development objects and fixed outer history.','Oracle corrections are diagnostic upper bounds, not expected gains.','The ablation selects only on each saved outer calibration partition and preserves held defects exactly.']}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 priorities=sorted(oracle,key=lambda x:x['score_delta_if_perfect'],reverse=True)[:3]
 (out/'REPORT.md').write_text('# Stack7 post-refit error budget\n\nThe official score decomposes into the saved quality and support-weighted defect terms. The largest perfect-label budgets are diagnostic only: '+', '.join(f"{x['label']} ({x['score_delta_if_perfect']:.3f})" for x in priorities)+'.\n\nThe fixed quality reconciliation ablation was selected on each outer calibration partition and evaluated once on held rows. It is repeated-development evidence and does not alter the delivered submission.\n')
 print(json.dumps({'metrics':metrics,'top_oracle':priorities,'quality_confusion':result['stack7_quality_confusion']},indent=2))
if __name__=='__main__':main()
