"""Describe hard-versus-KD quality errors and outer-dev visual support.

No model, threshold, or neighbor model is fitted.  The fixed 10-neighbor search
for each held object uses only the corresponding outer development IDs.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS
from src.nested_seven_contract import ids_sha256, validate_plan

SEEDS=(42,43)
COHORTS=("rescued","lost","persistent_fn","retained_tp")

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def summary(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    return {"rows":int(len(x)),"median":float(np.median(x)) if len(x) else None,
            "q25":float(np.quantile(x,.25)) if len(x) else None,
            "q75":float(np.quantile(x,.75)) if len(x) else None}

def profile(labels):
    labels=np.asarray(labels)
    if labels.ndim!=2 or labels.shape[1]!=11 or not np.isin(labels,[0,1]).all(): raise ValueError('binary labels before cast')
    defect=labels[:,:10].astype(np.uint16); code=(defect*(np.uint16(1)<<np.arange(10,dtype=np.uint16))).sum(1)
    out=[]
    for row,c in zip(defect,code):
        names=[TARGET_COLUMNS[i] for i in np.flatnonzero(row)]
        out.append('singleton:'+names[0] if len(names)==1 else ('multi:'+','.join(names) if names else 'none'))
    return np.asarray(out,dtype=str),code

def descriptors(cache, ids_path, query_ids):
    cache_ids=pd.read_csv(ids_path,dtype={'item_id':str})['item_id'].astype(str).tolist()
    if len(cache_ids)!=len(set(cache_ids)): raise ValueError('duplicate cache IDs')
    loc=pd.Index(cache_ids).get_indexer(query_ids)
    if (loc<0).any(): raise ValueError('cache missing IDs')
    raw=np.asarray(np.load(cache,mmap_mode='r')[loc],dtype=np.float32)
    if raw.shape!=(len(query_ids),6,2304) or not np.isfinite(raw).all(): raise ValueError('SigLIP cache schema')
    x=raw.mean(1); norm=np.linalg.norm(x,axis=1,keepdims=True)
    if (norm<=0).any() or not np.isfinite(norm).all(): raise ValueError('descriptor norm')
    return x/norm

def validate_fold_alignment(fold: np.ndarray, held_indices: np.ndarray, outer: int, expected_rows: int) -> None:
    values=np.asarray(fold)[np.asarray(held_indices)]
    if values.shape != (expected_rows,) or not np.all(values == outer):
        raise ValueError('outer fold alignment')

def neighbor_support(query, ref, ref_good, k=10):
    if len(ref)<k: raise ValueError('reference rows')
    fraction=np.empty(len(query),np.float32); nearest=np.empty(len(query),np.float32)
    for start in range(0,len(query),128):
        stop=min(start+128,len(query)); sim=query[start:stop]@ref.T
        order=np.argsort(-sim,axis=1,kind='stable')[:,:k]
        fraction[start:stop]=ref_good[order].mean(1); nearest[start:stop]=sim[np.arange(stop-start),order[:,0]]
    return fraction,nearest

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,required=True); args=ap.parse_args()
    start=time.monotonic(); cfg=json.loads(args.config.read_text()); out=Path(cfg['output'])
    if out.exists(): raise FileExistsError('fresh output required')
    required={'scripts/analyze_kd_good_error_profiles_r01.py',cfg['labels'],cfg['splits'],cfg['predictions'],cfg['siglip_cache'],cfg['siglip_ids']}
    required.update({'src/config.py','src/nested_seven_contract.py'})
    if cfg.get('neighbors') != 10: raise ValueError('fixed neighbors=10')
    if set(cfg['input_sha256'])!=required: raise ValueError('exact static pins required')
    for p,h in cfg['input_sha256'].items():
        if sha(p)!=h: raise ValueError('input changed: '+p)
    plan=json.loads(Path(cfg['splits']).read_text()); validate_plan(plan); splits=plan['outer_splits']
    with np.load(cfg['predictions'],allow_pickle=False) as z:
        pids=z['pooled_item_id'].astype(str); fold=z['pooled_outer_fold'].copy()
        pred={f'{arm}_{seed}':z[f'pooled_oof_{arm}_seed{seed}_binary'].copy() for arm in ('hard','stack7_kd') for seed in SEEDS}
    if len(pids)!=8964 or len(set(pids))!=8964 or any(x.shape!=(8964,11) or x.dtype!=np.int8 or not np.isin(x,[0,1]).all() for x in pred.values()): raise ValueError('saved binary schema')
    # All non-label source/canonical checks precede reading labels.
    expected=[]
    for outer in splits: expected += [str(x) for x in outer['held_ids']]
    if set(expected)!=set(pids) or len(expected)!=8964: raise ValueError('held union')
    cache=descriptors(cfg['siglip_cache'],cfg['siglip_ids'],pids)
    frame=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id')
    if not frame.index.is_unique or set(pids)!=set(frame.index): raise ValueError('label ID coverage')
    y=frame.loc[pids,TARGET_COLUMNS].to_numpy()
    if not np.isin(y,[0,1]).all(): raise ValueError('labels binary before cast')
    y=y.astype(np.int8); good=y[:,-1].astype(bool)
    if not np.array_equal(good,y[:,:10].sum(1)==0): raise ValueError('quality relation')
    prof,code=profile(y); rows=[]; fprows=[]; nsrows=[]; cohort_rows=[]
    loc={x:i for i,x in enumerate(pids)}
    for outer in splits:
        o=int(outer['outer']); dev=[str(x) for x in outer['dev_ids']]; held=[str(x) for x in outer['held_ids']]; hi=np.asarray([loc[x] for x in held])
        validate_fold_alignment(fold,hi,o,len(held))
        ref=descriptors(cfg['siglip_cache'],cfg['siglip_ids'],dev)
        refy=frame.loc[dev,TARGET_COLUMNS].to_numpy()
        if not np.isin(refy,[0,1]).all(): raise ValueError('dev labels binary')
        refgood=refy[:,-1].astype(bool)
        frac,nearest=neighbor_support(cache[hi],ref,refgood,cfg['neighbors'])
        for seed in SEEDS:
            hard=pred[f'hard_{seed}'][hi,-1].astype(bool); kd=pred[f'stack7_kd_{seed}'][hi,-1].astype(bool); g=good[hi]
            groups={'rescued':g&~hard&kd,'lost':g&hard&~kd,'persistent_fn':g&~hard&~kd,'retained_tp':g&hard&kd}
            if not np.array_equal(sum(v.astype(int) for v in groups.values()),g.astype(int)): raise ValueError('good cohort partition')
            for name,mask in groups.items():
                cohort_rows.append({'outer':o,'seed':seed,'cohort':name,'rows':int(mask.sum()),'good_neighbor_fraction':summary(frac[mask]),'nearest_cosine':summary(nearest[mask])})
                for value in np.flatnonzero(mask): nsrows.append({'item_id':held[value],'outer':o,'seed':seed,'cohort':name,'top10_good_fraction':float(frac[value]),'nearest_cosine':float(nearest[value])})
            for model,binary in [('hard',hard),('stack7_kd',kd)]:
                fp=(~g)&binary
                for kind,mask in [('singleton',fp & np.char.startswith(prof[hi],'singleton:')),('multi_defect',fp & np.char.startswith(prof[hi],'multi:'))]:
                    rows.append({'outer':o,'seed':seed,'model':model,'stratum':kind,'fp':int(mask.sum()),'defect_negative_rows':int(((~g)&(np.char.startswith(prof[hi],'singleton:') if kind=='singleton' else np.char.startswith(prof[hi],'multi:'))).sum()),'fp_rate':float(mask.sum()/max(1,((~g)&(np.char.startswith(prof[hi],'singleton:') if kind=='singleton' else np.char.startswith(prof[hi],'multi:'))).sum()))})
                for p in np.unique(prof[hi][fp]): fprows.append({'outer':o,'seed':seed,'model':model,'true_defect_profile':str(p),'fp':int((fp&(prof[hi]==p)).sum()),'profile_rows':int((prof[hi]==p).sum())})
    out.mkdir(parents=True)
    pd.DataFrame(cohort_rows).to_csv(out/'good_cohort_neighbor_summary.csv',index=False)
    pd.DataFrame(nsrows).to_csv(out/'good_cohort_neighbors.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'quality_fp_strata.csv',index=False)
    pd.DataFrame(fprows).to_csv(out/'quality_fp_exact_profiles.csv',index=False)
    result={'status':'completed','created_at':datetime.now(timezone.utc).isoformat(),'seeds':list(SEEDS),'neighbors':cfg['neighbors'],'splits':{'outer_dev_only':True,'outer_held_union_rows':8964,'dev_rows':[len(x['dev_ids']) for x in splits],'held_rows':[len(x['held_ids']) for x in splits]},'cohort_neighbor_summary':cohort_rows,'quality_fp_strata':rows,'exact_profile_file':'quality_fp_exact_profiles.csv','config_sha256':sha(args.config),'runner_sha256':sha(__file__),'input_sha256':cfg['input_sha256'],'seconds':time.monotonic()-start,'limitations':['Descriptive reused outer-held analysis; no causal claim about sparse regions.','Neighbor labels are restricted to the matching outer development split; calibration and held labels are absent from each search.','Nearest visual similarity is a frozen mean-six-view SigLIP proxy, not an identity or semantic ground truth.']}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':'completed','cohort_rows':len(cohort_rows),'fp_rows':len(rows)}))
if __name__=='__main__': main()
