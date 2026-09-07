"""Leakage-bounded baseline-versus-stat gate for lowpoly and simple only."""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, optimize_thresholds


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, ids):
    cols=[f'p_{x}' for x in TARGET_COLUMNS];d=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id')
    if not d.index.is_unique or not set(ids).issubset(d.index) or not set(cols).issubset(d):raise ValueError(f'alignment {path}')
    a=d.loc[ids,cols].to_numpy(float)
    if not np.isfinite(a).all() or ((a<0)|(a>1)).any():raise ValueError(f'probability {path}')
    return a


def fit_model(kind,x,y,seed):
    if kind=='logistic_gate':
        return make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=1000,random_state=seed)).fit(x,y)
    return CatBoostClassifier(depth=2,iterations=150,learning_rate=.03,l2_leaf_reg=10,thread_count=2,
        random_seed=seed,verbose=False,allow_writing_files=False).fit(x,y)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    c=json.load(open(args.config));out=Path(args.output)
    if (out/'results.json').exists():raise FileExistsError('fresh results required')
    md=Path(c['model_output']);md.mkdir(parents=True,exist_ok=False)
    lab=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id')
    if not lab.index.is_unique or not folds.index.is_unique or set(lab.index)!=set(folds.index):raise ValueError('label/fold IDs')
    ids=lab.index[folds.loc[lab.index,'fold'].to_numpy()==c['evaluation_fold']]
    if len(ids)!=c['expected_rows']:raise ValueError('row count')
    y=lab.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);prob={k:load(v,ids) for k,v in c['sources'].items()}
    p=np.stack(list(prob.values()),2);q=np.clip(p,1e-5,1-1e-5);logits=np.log(q/(1-q))
    common=np.column_stack([logits.reshape(len(ids),-1),p.mean(2),p.std(2),p.max(2)-p.min(2)])
    raw_base=.5*prob['siglip']+.5*prob['dino'];raw_stat=prob['stat']
    cur=np.load(c['current_predictions'],allow_pickle=False);spl=np.load(c['current_splits'],allow_pickle=False)
    if not np.array_equal(cur['item_id'].astype(str),ids.to_numpy(str)) or not np.array_equal(cur['y'],y):raise ValueError('saved baseline IDs')
    target_ix=[TARGET_COLUMNS.index(x) for x in c['targets']];outputs={};records=[];raw_saved={'item_id':ids.to_numpy(str),'y':y}
    for seed in c['seeds']:
      baseline=cur[f'baseline_s{seed}'].astype(np.int8);outputs[f'baseline_seed{seed}']=baseline.copy()
      for kind in c['methods']:outputs[f'{kind}_seed{seed}']=np.full_like(baseline,-1)
      held_seen=np.zeros(len(y),np.int8)
      for outer in range(3):
        pref=f'o{outer}_s{seed}';fit=spl[pref+'_fit'];cal=spl[pref+'_cal'];held=spl[pref+'_held'];held_seen[held]+=1
        if set(fit)&set(cal) or set(fit)&set(held) or set(cal)&set(held) or set(fit)|set(cal)|set(held)!=set(range(len(y))):raise ValueError('split')
        # Cross-fitted binary decisions create gate labels using fit rows only.
        cf_base=np.full((len(fit),len(target_ix)),-1,np.int8);cf_stat=np.full_like(cf_base,-1)
        for local_j,j in enumerate(target_ix):
          sk=StratifiedKFold(c['inner_gate_label_folds'],shuffle=True,random_state=seed+outer*31+j)
          for inner_train,inner_valid in sk.split(fit,y[fit,j]):
            tr=fit[inner_train];va=fit[inner_valid]
            bt=optimize_thresholds(y[tr],raw_base[tr])[j];st=optimize_thresholds(y[tr],raw_stat[tr])[j]
            cf_base[inner_valid,local_j]=(raw_base[va,j]>=bt).astype(np.int8);cf_stat[inner_valid,local_j]=(raw_stat[va,j]>=st).astype(np.int8)
        base_t=optimize_thresholds(y[fit],raw_base[fit]);stat_t=optimize_thresholds(y[fit],raw_stat[fit])
        base_cal=(raw_base[cal]>=base_t).astype(np.int8);stat_cal=(raw_stat[cal]>=stat_t).astype(np.int8);stat_held=(raw_stat[held]>=stat_t).astype(np.int8)
        for kind in c['methods']:
          gate_cal=np.zeros((len(cal),len(target_ix)));gate_held=np.zeros((len(held),len(target_ix)));model_files=[];fit_counts=[]
          for local_j,j in enumerate(target_ix):
            disagree=cf_base[:,local_j]!=cf_stat[:,local_j]
            gy=(cf_stat[disagree,local_j]==y[fit[disagree],j]).astype(np.int8)
            if len(gy)<20 or len(np.unique(gy))!=2:raise ValueError('gate label support')
            train_x=np.column_stack([common[fit[disagree]],cf_base[disagree,local_j],cf_stat[disagree,local_j],cf_stat[disagree,local_j]-cf_base[disagree,local_j]])
            model=fit_model(kind,train_x,gy,seed+outer*101+j)
            cal_x=np.column_stack([common[cal],base_cal[:,j],stat_cal[:,j],stat_cal[:,j]-base_cal[:,j]])
            held_x=np.column_stack([common[held],baseline[held,j],stat_held[:,j],stat_held[:,j]-baseline[held,j]])
            gate_cal[:,local_j]=model.predict_proba(cal_x)[:,1];gate_held[:,local_j]=model.predict_proba(held_x)[:,1]
            fn=md/f'{kind}_o{outer}_s{seed}_{TARGET_COLUMNS[j].split(":")[1]}{(".joblib" if kind=="logistic_gate" else ".cbm")}'
            joblib.dump(model,fn) if kind=='logistic_gate' else model.save_model(fn);model_files.append(str(fn));fit_counts.append({'target':TARGET_COLUMNS[j],'fit_disagreements':int(disagree.sum()),'stat_correct':int(gy.sum()),'baseline_correct':int((1-gy).sum())})
          # One group threshold for both labels; descending order makes zero-change win ties.
          best=None
          for threshold in c['gate_threshold_grid']:
            candidate=base_cal.copy()
            for local_j,j in enumerate(target_ix):
              choose=(base_cal[:,j]!=stat_cal[:,j])&(gate_cal[:,local_j]>=threshold);candidate[choose,j]=stat_cal[choose,j]
            objective=sum(f1_score(y[cal,j],candidate[:,j],zero_division=0)*int(y[:,j].sum()) for j in target_ix)
            value=(float(objective),float(threshold),candidate)
            if best is None or value[0]>best[0]:best=value
          _,threshold,_=best;candidate=baseline[held].copy();changed={}
          for local_j,j in enumerate(target_ix):
            choose=(baseline[held,j]!=stat_held[:,j])&(gate_held[:,local_j]>=threshold);candidate[choose,j]=stat_held[choose,j];changed[TARGET_COLUMNS[j]]=int(choose.sum())
          outputs[f'{kind}_seed{seed}'][held]=candidate;raw_saved[f'{pref}_{kind}_gate_cal']=gate_cal;raw_saved[f'{pref}_{kind}_gate_held']=gate_held
          frozen=[j for j in range(11) if j not in target_ix]
          if not np.array_equal(candidate[:,frozen],baseline[held][:,frozen]):raise ValueError('frozen labels')
          records.append({'outer':outer,'seed':seed,'method':kind,'fit_rows':len(fit),'calibration_rows':len(cal),'held_rows':len(held),'gate_fit_counts':fit_counts,'group_threshold':threshold,'zero_change_enabled':1.01 in c['gate_threshold_grid'],'changed_rows_by_target':changed,'baseline_metrics':competition_score(y[held],baseline[held]),'candidate_metrics':competition_score(y[held],candidate),'score_delta':competition_score(y[held],candidate)['score']-competition_score(y[held],baseline[held])['score'],'model_files':model_files})
      if not np.all(held_seen==1):raise ValueError('held coverage')
    np.savez_compressed(out/'predictions.npz',item_id=ids.to_numpy(str),y=y,**outputs);np.savez_compressed(out/'raw_gate_probabilities.npz',**raw_saved)
    rng=np.random.default_rng(c['bootstrap_seed']);summaries=[]
    for seed in c['seeds']:
      b=outputs[f'baseline_seed{seed}']
      for kind in c['methods']:
        v=outputs[f'{kind}_seed{seed}'];frozen=[j for j in range(11) if j not in target_ix]
        if (v<0).any() or not np.array_equal(v[:,frozen],b[:,frozen]):raise ValueError('pooled invariant')
        ds=[]
        for _ in range(c['bootstrap_replicates']):
          ix=rng.integers(0,len(y),len(y));ds.append(competition_score(y[ix],v[ix])['score']-competition_score(y[ix],b[ix])['score'])
        summaries.append({'seed':seed,'method':kind,'baseline_metrics':competition_score(y,b),'candidate_metrics':competition_score(y,v),'score_delta':competition_score(y,v)['score']-competition_score(y,b)['score'],'target_f1':{TARGET_COLUMNS[j]:{'baseline':float(f1_score(y[:,j],b[:,j])),'candidate':float(f1_score(y[:,j],v[:,j])),'delta':float(f1_score(y[:,j],v[:,j])-f1_score(y[:,j],b[:,j]))} for j in target_ix},'changed_cells':int((v!=b).sum()),'paired_row_bootstrap_95':np.quantile(ds,[.025,.975]).tolist(),'outer_score_deltas':[x['score_delta'] for x in records if x['seed']==seed and x['method']==kind]})
    result={'run_id':c['run_id'],'rows':len(y),'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'summaries':summaries,'per_outer':records,'source_sha256':{p:sha(p) for p in list(c['sources'].values())+[c['labels'],c['folds'],c['current_predictions'],c['current_splits']]},'config_sha256':sha(args.config),'script_sha256':sha(__file__),'note':'Exploratory reused fold0. Only lowpoly/simple may change; exact current baseline is matched on held. Gate-label decisions are cross-fitted inside fit; group threshold/disable uses calibration only; no held selection.'}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
