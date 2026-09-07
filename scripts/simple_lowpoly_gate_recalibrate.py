"""Exact-block corrected simple/lowpoly gate after invalid r01."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
import joblib,numpy as np,pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_thresholds

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,ids):
 cols=['p_'+x for x in TARGET_COLUMNS];d=pd.read_csv(p,dtype={'item_id':str}).set_index('item_id')
 if not d.index.is_unique or not set(ids).issubset(d.index) or not set(cols).issubset(d):raise ValueError(p)
 a=d.loc[ids,cols].to_numpy(float)
 if not np.isfinite(a).all() or ((a<0)|(a>1)).any():raise ValueError(p)
 return a
def fit_gate(method,x,y,seed):
 if method=='logistic_gate':return make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=1000,random_state=seed)).fit(x,y)
 return CatBoostClassifier(depth=2,iterations=150,learning_rate=.03,l2_leaf_reg=10,thread_count=2,random_seed=seed,verbose=False,allow_writing_files=False).fit(x,y)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);a=ap.parse_args();c=json.load(open(a.config));out=Path(a.output)
 if (out/'results.json').exists():raise FileExistsError('fresh result required')
 lab=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');fo=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id')
 if not lab.index.is_unique or not fo.index.is_unique or set(lab.index)!=set(fo.index):raise ValueError('IDs')
 ids=lab.index[fo.loc[lab.index,'fold'].to_numpy()==0];y=lab.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);prob={k:load(v,ids) for k,v in c['sources'].items()}
 p=np.stack(list(prob.values()),2);q=np.clip(p,1e-5,1-1e-5);logits=np.log(q/(1-q));common=np.column_stack([logits.reshape(len(ids),-1),p.mean(2),p.std(2),p.max(2)-p.min(2)])
 rawbase=.45*prob['siglip']+.45*prob['dino']+.10*prob['stat'];rawstat=prob['stat'];cur=np.load(c['current_predictions'],allow_pickle=False);spl=np.load(c['current_splits'],allow_pickle=False)
 if not np.array_equal(cur['item_id'].astype(str),ids.to_numpy(str)) or not np.array_equal(cur['y'],y):raise ValueError('baseline')
 ti=[TARGET_COLUMNS.index(x) for x in c['targets']];outputs={};records=[];rawsave={'item_id':ids.to_numpy(str),'y':y};model_hash={};md=Path(c['model_output']);md.mkdir(parents=True,exist_ok=False)
 for seed in c['seeds']:
  baseline=cur[f'baseline_s{seed}'].astype(np.int8);outputs[f'baseline_seed{seed}']=baseline.copy()
  for method in c['methods']:outputs[f'{method}_seed{seed}']=np.full_like(y,-1)
  for outer in range(3):
   pref=f'o{outer}_s{seed}';fit=spl[pref+'_fit'];cal=spl[pref+'_cal'];held=spl[pref+'_held']
   if set(fit)&set(cal) or set(fit)&set(held) or set(cal)&set(held) or set(fit)|set(cal)|set(held)!=set(range(len(y))):raise ValueError('split')
   # Matched current baseline: calibration thresholds are applied to both cal and held.
   bt=optimize_thresholds(y[cal],rawbase[cal]);bc=(rawbase[cal]>=bt).astype(np.int8);bh=(rawbase[held]>=bt).astype(np.int8)
   if not np.array_equal(bh[:,ti],baseline[held][:,ti]):raise ValueError('held baseline recipe mismatch')
   st=optimize_thresholds(y[fit],rawstat[fit]);sc=(rawstat[cal]>=st).astype(np.int8);sh=(rawstat[held]>=st).astype(np.int8)
   cfbase=np.full((len(fit),2),-1,np.int8);cfstat=np.full_like(cfbase,-1)
   for k,j in enumerate(ti):
    sk=StratifiedKFold(c['inner_gate_label_folds'],shuffle=True,random_state=seed+outer*31+j)
    for itr,iva in sk.split(fit,y[fit,j]):
     tr=fit[itr];va=fit[iva];ibt=optimize_thresholds(y[tr],rawbase[tr]);ist=optimize_thresholds(y[tr],rawstat[tr])
     cfbase[iva,k]=(rawbase[va,j]>=ibt[j]).astype(np.int8);cfstat[iva,k]=(rawstat[va,j]>=ist[j]).astype(np.int8)
   for method in c['methods']:
    gc=np.zeros((len(cal),2));gh=np.zeros((len(held),2));files=[];fit_counts=[]
    for k,j in enumerate(ti):
     disagree=cfbase[:,k]!=cfstat[:,k];gy=(cfstat[disagree,k]==y[fit[disagree],j]).astype(np.int8)
     if len(gy)<20 or len(np.unique(gy))!=2:raise ValueError('gate support')
     tx=np.column_stack([common[fit[disagree]],cfbase[disagree,k],cfstat[disagree,k],cfstat[disagree,k]-cfbase[disagree,k]])
     m=fit_gate(method,tx,gy,seed+outer*101+j);ext='.joblib' if method=='logistic_gate' else '.cbm';fn=md/f'{method}_o{outer}_s{seed}_{TARGET_COLUMNS[j].split(":")[1]}{ext}'
     joblib.dump(m,fn) if method=='logistic_gate' else m.save_model(fn)
     cx=np.column_stack([common[cal],bc[:,j],sc[:,j],sc[:,j]-bc[:,j]]);hx=np.column_stack([common[held],bh[:,j],sh[:,j],sh[:,j]-bh[:,j]])
     gc[:,k]=m.predict_proba(cx)[:,1];gh[:,k]=m.predict_proba(hx)[:,1];files.append(str(fn));model_hash[str(fn)]=sha(fn);fit_counts.append({'target':TARGET_COLUMNS[j],'fit_disagreements':int(disagree.sum()),'stat_correct':int(gy.sum()),'baseline_correct':int((1-gy).sum())})
    best=None
    for threshold in c['gate_threshold_grid']:
     cp=bc.copy()
     for k,j in enumerate(ti):
      choose=(bc[:,j]!=sc[:,j])&(gc[:,k]>=threshold);cp[choose,j]=sc[choose,j]
     objective=sum(f1_score(y[cal,j],cp[:,j],zero_division=0)*int(y[cal,j].sum()) for j in ti)
     if best is None or objective>best[0]:best=(float(objective),float(threshold))
    threshold=best[1];candidate=baseline[held].copy();changed={}
    for k,j in enumerate(ti):
     choose=(bh[:,j]!=sh[:,j])&(gh[:,k]>=threshold);candidate[choose,j]=sh[choose,j];changed[TARGET_COLUMNS[j]]=int(choose.sum())
    frozen=[j for j in range(11) if j not in ti]
    if not np.array_equal(candidate[:,frozen],baseline[held][:,frozen]):raise ValueError('frozen')
    outputs[f'{method}_seed{seed}'][held]=candidate;rawsave[f'{pref}_{method}_cal']=gc;rawsave[f'{pref}_{method}_held']=gh
    records.append({'outer':outer,'seed':seed,'method':method,'fit_rows':len(fit),'calibration_rows':len(cal),'held_rows':len(held),'gate_fit_counts':fit_counts,'group_threshold':threshold,'calibration_supports':{TARGET_COLUMNS[j]:int(y[cal,j].sum()) for j in ti},'matched_baseline_asserted':True,'changed_rows_by_target':changed,'score_delta':competition_score(y[held],candidate)['score']-competition_score(y[held],baseline[held])['score'],'model_files':files})
 rng=np.random.default_rng(c['bootstrap_seed']);summary=[]
 for seed in c['seeds']:
  b=outputs[f'baseline_seed{seed}']
  for method in c['methods']:
   v=outputs[f'{method}_seed{seed}'];frozen=[j for j in range(11) if j not in ti]
   if (v<0).any() or not np.array_equal(v[:,frozen],b[:,frozen]):raise ValueError('pooled')
   ds=[]
   for _ in range(c['bootstrap_replicates']):
    ix=rng.integers(0,len(y),len(y));ds.append(competition_score(y[ix],v[ix])['score']-competition_score(y[ix],b[ix])['score'])
   summary.append({'seed':seed,'method':method,'baseline_metrics':competition_score(y,b),'candidate_metrics':competition_score(y,v),'score_delta':competition_score(y,v)['score']-competition_score(y,b)['score'],'target_f1':{TARGET_COLUMNS[j]:{'baseline':float(f1_score(y[:,j],b[:,j])),'candidate':float(f1_score(y[:,j],v[:,j])),'delta':float(f1_score(y[:,j],v[:,j])-f1_score(y[:,j],b[:,j]))} for j in ti},'changed_cells':int((v!=b).sum()),'paired_row_bootstrap_95':np.quantile(ds,[.025,.975]).tolist(),'outer_score_deltas':[x['score_delta'] for x in records if x['seed']==seed and x['method']==method]})
 np.savez_compressed(out/'predictions.npz',item_id=ids.to_numpy(str),y=y,**outputs);np.savez_compressed(out/'raw_gate_probabilities.npz',**rawsave);shutil.copyfile(c['current_splits'],out/'splits.npz')
 result={'run_id':c['run_id'],'rows':len(y),'summaries':summary,'per_outer':records,'model_sha256':model_hash,'source_sha256':{p:sha(p) for p in list(c['sources'].values())+[c['labels'],c['folds'],c['current_predictions'],c['current_splits']]},'config_sha256':sha(a.config),'script_sha256':sha(__file__),'correction':'Exact .45/.45/.10 block baseline. Gate labels internally cross-fitted inside fit. Calibration objective uses only cal supports. Baseline decision feature uses the same cal-fitted threshold on cal and held; held target predictions equal exact saved baseline before gating.'}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
