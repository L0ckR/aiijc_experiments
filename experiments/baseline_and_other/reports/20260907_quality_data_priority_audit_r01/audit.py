import hashlib,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score
R=Path(__file__).resolve().parents[4]; O=Path(__file__).parent; C=json.loads((O/'config.json').read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
labels=pd.read_csv(R/C['labels'],dtype={'item_id':str}).set_index('item_id'); folds=pd.read_csv(R/C['folds'],dtype={'item_id':str}).set_index('item_id').loc[labels.index,'fold']; y=labels[TARGET_COLUMNS].to_numpy(np.int8)
prod=np.load(R/C['production_fold0']); ids=prod['item_id'].astype(str); yp=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8); pred=prod['prediction'].astype(np.int8); assert np.array_equal(folds.loc[ids].to_numpy(),np.zeros(len(ids)))
m=competition_score(yp,pred); f=f1_score(yp,pred,average=None,zero_division=0); supp=yp[:,:-1].sum(0); manual=10*f[-1]+10*np.sum(supp*f[:-1])/supp.sum(); assert abs(manual-m['score'])<1e-12
raw={}; fold_raw={}
for name,p in C['raw_oof'].items():
 d=pd.read_csv(R/p,dtype={'item_id':str}).set_index('item_id'); assert d.index.is_unique and set(d.index)==set(labels.index); raw[name]=d.loc[ids,['p_'+x for x in TARGET_COLUMNS]].to_numpy(float); a=d.loc[labels.index,'p_OUTPUT:quality'].to_numpy(float); fold_raw[name]=[{"fold":int(k),"n":int((folds.to_numpy()==k).sum()),"prevalence":float(y[folds.to_numpy()==k,-1].mean()),"ap":float(average_precision_score(y[folds.to_numpy()==k,-1],a[folds.to_numpy()==k])),"auc":float(roc_auc_score(y[folds.to_numpy()==k,-1],a[folds.to_numpy()==k]))} for k in sorted(folds.unique())]
qerr=pred[:,-1]!=yp[:,-1]; count=yp[:,:-1].sum(1); strata=[]
for k in range(0,7):
 z=count==k
 if z.any(): strata.append({'true_defect_count':k,'n':int(z.sum()),'errors':int((z&qerr).sum()),'error_rate':float(qerr[z].mean()),'fp':int(((pred[:,-1]==1)&(yp[:,-1]==0)&z).sum()),'fn':int(((pred[:,-1]==0)&(yp[:,-1]==1)&z).sum())})
sole=[]
for j,n in enumerate(TARGET_COLUMNS[:-1]):
 z=(count==1)&(yp[:,j]==1); sole.append({'label':n,'n':int(z.sum()),'quality_fp':int(((pred[:,-1]==1)&z).sum()),'fp_rate':float(pred[z,-1].mean())})
P=np.stack([raw[n][:,-1] for n in raw],1); std=P.std(1); disagree=((P>=.5).min(1)!=(P>=.5).max(1)); source_diag={'names':list(raw),'pairwise_probability_correlation':np.corrcoef(P,rowvar=False).tolist(),'threshold05_disagreement_n':int(disagree.sum()),'production_error_rate_disagree':float(qerr[disagree].mean()),'production_error_rate_agree':float(qerr[~disagree].mean()),'mean_std_error':float(std[qerr].mean()),'mean_std_correct':float(std[~qerr].mean())}
dups={}
for ext in ('png','npz'):
 groups=defaultdict(list)
 for p in (R/'data/AIC_data/train').glob('*.'+ext): groups[sha(p)].append(p.stem)
 gs=[v for v in groups.values() if len(v)>1]; conflicts=[]; cross=0
 for g in gs:
  yy=labels.loc[g,TARGET_COLUMNS].drop_duplicates(); conflicts.append({'ids':g,'label_patterns':len(yy)}) if len(yy)>1 else None
  cross+=len(set(folds.loc[g]))>1
 dups[ext]={'duplicate_groups':len(gs),'duplicate_objects':sum(map(len,gs)),'cross_fold_groups':int(cross),'label_conflict_groups':len(conflicts),'conflicts':conflicts[:20]}
fold_labels=[]
for k in sorted(folds.unique()):
 z=folds.to_numpy()==k; fold_labels.append({'fold':int(k),'n':int(z.sum()),'prevalence':dict(zip(TARGET_COLUMNS,y[z].mean(0).tolist()))})
result={'created_at':pd.Timestamp.now(tz='UTC').isoformat(),'production':{'rows':len(ids),'metrics':m,'manual_score':manual,'per_label_f1':dict(zip(TARGET_COLUMNS,f.tolist())),'quality_confusion':{'tp':int(((yp[:,-1]==1)&(pred[:,-1]==1)).sum()),'fp':int(((yp[:,-1]==0)&(pred[:,-1]==1)).sum()),'fn':int(((yp[:,-1]==1)&(pred[:,-1]==0)).sum())},'quality_error_by_true_defect_count':strata,'sole_defect_quality_fp':sole},'truth_contract':{'quality_equals_zero_defects_all8964':bool(np.array_equal(y[:,-1],y[:,:-1].sum(1)==0))},'fold_label_prevalence':fold_labels,'raw_quality_by_fold':fold_raw,'fold0_source_disagreement':source_diag,'exact_duplicate_audit':dups,'source_sha256':{p:sha(R/p) for p in [C['labels'],C['folds'],C['production_fold0'],*C['raw_oof'].values()]},'script_sha256':sha(__file__),'interpretation':'Descriptive only; no fitted candidate, oracle correction, or score claim.'}
(O/'results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps({'score':m['score'],'q':m['quality_f1'],'errors':int(qerr.sum()),'dups':dups,'source_diag':source_diag},indent=2))
