"""Descriptive score/error decomposition for corrected seven-source screen."""
import argparse,json,sys
from pathlib import Path
import numpy as np,joblib
from sklearn.metrics import f1_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS

def counts(y,p):
 return {'tp':int(((y==1)&(p==1)).sum()),'fp':int(((y==0)&(p==1)).sum()),'fn':int(((y==1)&(p==0)).sum()),'tn':int(((y==0)&(p==0)).sum())}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--models',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();z=np.load(a.input,allow_pickle=True);y=z['y'];support=y.sum(0);w=np.r_[10*support[:-1]/support[:-1].sum(),10.]
 out={'source_predictions':a.input,'source_models':a.models,'labels':TARGET_COLUMNS,'support':support.astype(int).tolist(),'score_weight':w.tolist(),'seeds':{},'mean':{},'note':'Post-hoc descriptive decomposition of already-fixed r02 predictions. Per-label contribution is score_weight*(candidate F1 - baseline F1); contributions sum to score delta aside from floating point.'}
 aggregate=[]
 for seed in (42,43):
  b=z[f'baseline_best_s{seed}'];c=z[f'same_label_7source_s{seed}'];rows=[]
  for j,name in enumerate(TARGET_COLUMNS):
   fb=f1_score(y[:,j],b[:,j],zero_division=0);fc=f1_score(y[:,j],c[:,j],zero_division=0)
   rows.append({'target':name,'support':int(support[j]),'weight':float(w[j]),'baseline_f1':float(fb),'candidate_f1':float(fc),'f1_delta':float(fc-fb),'score_contribution':float(w[j]*(fc-fb)),'baseline_confusion':counts(y[:,j],b[:,j]),'candidate_confusion':counts(y[:,j],c[:,j])})
  q=y[:,-1];bq=b[:,-1];cq=c[:,-1];correct=(q==0)&(bq==1)&(cq==0);introduced=(q==0)&(bq==0)&(cq==1)
  def defect_profile(mask): return {'rows':int(mask.sum()),'defect_positive_counts':{name:int(y[mask,j].sum()) for j,name in enumerate(TARGET_COLUMNS[:-1])},'zero_defect_rows':int((y[mask,:-1].sum(1)==0).sum()),'mean_defects_per_row':float(y[mask,:-1].sum(1).mean()) if mask.any() else 0.}
  out['seeds'][str(seed)]={'baseline_score':float(10*(f1_score(q,bq,zero_division=0)+f1_score(y[:,:-1],b[:,:-1],average='weighted',zero_division=0))),'candidate_score':float(10*(f1_score(q,cq,zero_division=0)+f1_score(y[:,:-1],c[:,:-1],average='weighted',zero_division=0))),'score_delta':float(sum(r['score_contribution'] for r in rows)),'per_target':rows,'quality_prediction_transitions':{'quality_fp_corrected':defect_profile(correct),'quality_fp_introduced':defect_profile(introduced),'quality_tp_lost':int(((q==1)&(bq==1)&(cq==0)).sum()),'quality_tp_gained':int(((q==1)&(bq==0)&(cq==1)).sum()),'quality_fp_net_change':int(introduced.sum()-correct.sum())}}
  aggregate.append(rows)
 mean=[]
 for j,name in enumerate(TARGET_COLUMNS):
  rr=[a[j] for a in aggregate];mean.append({'target':name,'mean_f1_delta':float(np.mean([x['f1_delta'] for x in rr])),'mean_score_contribution':float(np.mean([x['score_contribution'] for x in rr])),'seed_score_contribution':[x['score_contribution'] for x in rr]})
 out['mean']={'per_target':mean,'score_delta':float(np.mean([out['seeds'][str(s)]['score_delta'] for s in (42,43)]))}
 coef=[]
 for j,name in enumerate(TARGET_COLUMNS):
  m=joblib.load(Path(a.models)/f'target_{j:02d}.joblib');coef.append({'target':name,'logit_coefficients':{k:float(v) for k,v in zip(['siglip_current','dino_current','stat_current','convnext_base','convnext_run_a','convnext_geometry','convnext_run_b'],m.coef_[0])}})
 out['full_oof_refit_coefficients']=coef
 Path(a.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
