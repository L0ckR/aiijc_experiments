"""Evaluate predeclared VLM SFT defect-only blends once both prediction files exist."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_thresholds

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_baseline(path, n):
    z=np.load(path,allow_pickle=False)
    if set(z.files)!={'probabilities','thresholds','alpha','rule'}: raise ValueError('baseline NPZ schema')
    p=z['probabilities'].astype(float); t=z['thresholds'].astype(float); a=float(z['alpha']); r=str(z['rule'])
    if p.shape!=(n,11) or t.shape!=(11,) or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all() or r not in ('product','max'): raise ValueError('baseline NPZ values')
    return p,t,a,r
def load_candidate(path, ids):
    z=np.load(path,allow_pickle=False)
    if set(('ids','probabilities','columns'))-set(z.files): raise ValueError('candidate requires ids, probabilities and columns')
    got=z['ids'].astype(str); p=z['probabilities'].astype(float); columns=z['columns'].astype(str).tolist()
    if columns!=TARGET_COLUMNS or not np.array_equal(got,ids) or p.shape!=(len(ids),11) or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all(): raise ValueError('candidate ID/probability contract')
    return p
def contribution(y,b,c):
    support=y.sum(0);weights=np.r_[10*support[:-1]/support[:-1].sum(),10.];rows=[]
    for j,target in enumerate(TARGET_COLUMNS):
        fb=f1_score(y[:,j],b[:,j],zero_division=0);fc=f1_score(y[:,j],c[:,j],zero_division=0)
        rows.append({'target':target,'support':int(support[j]),'weight':float(weights[j]),'baseline_f1':float(fb),'candidate_f1':float(fc),'f1_delta':float(fc-fb),'score_contribution':float(weights[j]*(fc-fb))})
    return rows
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();cp=Path(args.config);cfg=json.loads(cp.read_text());out=Path(cfg['output'])
    if (out/'results.json').exists(): raise FileExistsError('fresh output required')
    manifest=json.loads(Path(cfg['manifest']).read_text());parts=manifest['parts'];ids=np.asarray(sum((parts[k]['ids'] for k in ('train','calibration','screen')),[]),str)
    if len(ids)!=3074 or len(set(ids))!=3074 or [len(parts[k]['ids']) for k in ('train','calibration','screen')]!=[1553,500,1021]:raise ValueError('fixed split contract')
    labels=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id');y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);cal=slice(1553,2053);screen=slice(2053,None)
    arm_indices={'semantic_four':[0,6,8,9],'all_defects':list(range(10))};expected={k:cfg['arms'][k]['targets'] for k in arm_indices}
    if expected['semantic_four']!=['OUTPUT:abstract','OUTPUT:partial','OUTPUT:set','OUTPUT:simple'] or expected['all_defects']!=TARGET_COLUMNS[:-1]:raise ValueError('predeclared arm targets altered')
    records=[];source_hashes={'manifest':sha(cfg['manifest']),'labels':sha(cfg['labels']),'config':sha(cp),'script':sha(__file__)}
    for seed in cfg['seeds']:
        base_path=cfg['baseline'][str(seed)];cand_path=cfg['candidate'][str(seed)]
        baseline_p,base_t,base_a,base_r=load_baseline(base_path,len(ids));candidate_p=load_candidate(cand_path,ids[1553:])
        baseline_binary=(enforce_quality_consistency(baseline_p,base_a,base_r)>=base_t).astype(np.int8);base_metrics=competition_score(y[screen],baseline_binary[screen])
        source_hashes[f'baseline_{seed}']=sha(base_path);source_hashes[f'candidate_{seed}']=sha(cand_path)
        for name,indices in arm_indices.items():
            mixed=.9*baseline_p[1553:]+.1*candidate_p
            thresholds=optimize_thresholds(y[cal,indices],mixed[:500,indices])
            binary=baseline_binary.copy();binary[screen,indices]=(mixed[500:,indices]>=thresholds).astype(np.int8)
            if not np.array_equal(binary[:,10],baseline_binary[:,10]):raise RuntimeError('quality changed')
            metrics=competition_score(y[screen],binary[screen]);rng=np.random.default_rng(20260907+seed);delta=[]
            for _ in range(500):
                ix=rng.integers(0,1021,1021);delta.append(competition_score(y[screen][ix],binary[screen][ix])['score']-competition_score(y[screen][ix],baseline_binary[screen][ix])['score'])
            records.append({'seed':seed,'arm':name,'targets':[TARGET_COLUMNS[i] for i in indices],'weight':{'baseline':.9,'vlm_sft':.1},'baseline_calibration':{'alpha':base_a,'rule':base_r,'thresholds':base_t.tolist()},'candidate_changed_thresholds':{TARGET_COLUMNS[i]:float(thresholds[q]) for q,i in enumerate(indices)},'baseline_metrics_replay':base_metrics,'metrics':metrics,'delta':metrics['score']-base_metrics['score'],'conditional_bootstrap95':np.quantile(delta,[.025,.975]).tolist(),'quality_binary_exact':True,'per_label':contribution(y[screen],baseline_binary[screen],binary[screen])})
    result={'status':'completed','rows':{'train':1553,'calibration':500,'screen':1021},'target_order':TARGET_COLUMNS,'arms_predeclared':cfg['arms'],'records':records,'source_sha256':source_hashes,'note':'Evaluation on the existing development screen. VLM thresholds are fit only on calibration500 for predeclared changed labels; baseline quality and untouched labels are exact saved-baseline binaries. Conditional bootstrap is descriptive and not model-selection adjusted.'}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'records':[{k:r[k] for k in ('seed','arm','delta','quality_binary_exact')} for r in records]},indent=2))
if __name__=='__main__':main()
