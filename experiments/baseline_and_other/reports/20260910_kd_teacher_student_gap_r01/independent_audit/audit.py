"""Saved independent verifier for the read-only teacher/student gap output."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
from src.config import TARGET_COLUMNS
ROOT=Path(__file__).resolve().parents[5];RUN=ROOT/'experiments/baseline_and_other/reports/20260910_kd_teacher_student_gap_r01'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def confusion(y,b):
 tp=int(((y==1)&(b==1)).sum());fp=int(((y==0)&(b==1)).sum());fn=int(((y==1)&(b==0)).sum());return {'tp':tp,'fp':fp,'fn':fn,'f1':2*tp/max(1,2*tp+fp+fn)}
def complementarity(y,t,s):
 out=[]
 for j,name in enumerate(TARGET_COLUMNS):
  a,b,c=y[:,j],t[:,j],s[:,j];out.append({'target':name,'support':int(a.sum()),'teacher':confusion(a,b),'student':confusion(a,c),'teacher_correct_student_wrong':int(((b==a)&(c!=a)).sum()),'student_correct_teacher_wrong':int(((c==a)&(b!=a)).sum()),'both_wrong':int(((c!=a)&(b!=a)).sum()),'binary_disagreement':int((b!=c).sum())})
 return out
def cohorts(y,t,s):
 y=y.astype(bool);t=t.astype(bool);s=s.astype(bool);return {'good_both_tp':int((y&t&s).sum()),'good_teacher_only_tp':int((y&t&~s).sum()),'good_student_only_tp':int((y&~t&s).sum()),'good_both_fn':int((y&~t&~s).sum()),'bad_both_tn':int((~y&~t&~s).sum()),'bad_teacher_only_fp':int((~y&t&~s).sum()),'bad_student_only_fp':int((~y&~t&s).sum()),'bad_both_fp':int((~y&t&s).sum())}
def main():
 cfg=json.loads((RUN/'config.json').read_text());prod=json.loads((RUN/'output/results.json').read_text());plan=json.loads((ROOT/cfg['splits']).read_text());assert all(sha(ROOT/p)==h for p,h in cfg['input_sha256'].items()) and prod['status']=='completed'
 with np.load(ROOT/cfg['teacher_predictions'],allow_pickle=False) as t,np.load(ROOT/cfg['student_predictions'],allow_pickle=False) as s:
  ids=t['item_id'].astype(str).tolist();assert ids==s['pooled_item_id'].astype(str).tolist()==plan['item_ids'] and np.array_equal(t['outer_fold'],s['pooled_outer_fold']);y=t['labels'].astype(np.int8);raw=t['stack7_probability'];binary=t['stack7_binary'].astype(np.int8);canonical=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy();assert np.isin(canonical,(0,1)).all() and np.array_equal(y,canonical.astype(np.int8));loc={x:i for i,x in enumerate(ids)};checked=0;pooled={}
  for outer in plan['outer_splits']:
   o=outer['outer'];hi=np.asarray([loc[x] for x in outer['held_ids']]);assert np.all(t['outer_fold'][hi]==o) and np.array_equal(t[f'o{o}_stack7_held_q'],raw[hi])
   for seed in (42,43):
    sr=s[f'pooled_oof_stack7_kd_seed{seed}_raw'];sb=s[f'pooled_oof_stack7_kd_seed{seed}_binary'].astype(np.int8);saved=next(x for x in prod['outer_records'] if x['outer']==o and x['seed']==seed);assert saved['teacher_vs_student']==complementarity(y[hi],binary[hi],sb[hi]) and saved['quality_cohorts']==cohorts(y[hi,-1],binary[hi,-1],sb[hi,-1]) and np.array_equal(saved['raw_ap_teacher'],average_precision_score(y[hi],raw[hi],average=None)) and np.array_equal(saved['raw_ap_student'],average_precision_score(y[hi],sr[hi],average=None));checked+=1
  for seed in (42,43):
   sr=s[f'pooled_oof_stack7_kd_seed{seed}_raw'];sb=s[f'pooled_oof_stack7_kd_seed{seed}_binary'].astype(np.int8);saved=prod['pooled'][str(seed)];ta=average_precision_score(y,raw,average=None);sa=average_precision_score(y,sr,average=None);assert saved['teacher_vs_student']==complementarity(y,binary,sb) and saved['quality_cohorts']==cohorts(y[:,-1],binary[:,-1],sb[:,-1]) and np.array_equal(saved['raw_ap_teacher'],ta) and np.array_equal(saved['raw_ap_student'],sa);pooled[str(seed)]={'quality_cohorts':saved['quality_cohorts'],'quality_teacher':saved['teacher_vs_student'][10]['teacher'],'quality_student':saved['teacher_vs_student'][10]['student'],'mean_raw_ap_teacher':float(ta.mean()),'mean_raw_ap_student':float(sa.mean()),'quality_raw_ap_teacher':float(ta[10]),'quality_raw_ap_student':float(sa[10])}
 result={'status':'passed','verification':'r02_saved_source','producer_results_sha256':sha(RUN/'output/results.json'),'canonical_rows':len(ids),'outer_seed_records_checked':checked,'teacher_raw_is_saved_stack7_probability':True,'manual_confusion_cohorts_ap_exact':True,'pooled':pooled};(RUN/'independent_audit/verification_r02.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
