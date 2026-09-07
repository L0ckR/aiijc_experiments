"""Fixed raw-probability text soft-blends into the fold-0 production recipe."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, optimize_thresholds
from sklearn.metrics import average_precision_score, f1_score

DEFECTS = TARGET_COLUMNS[:10]

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, value): Path(path).write_text(json.dumps(value, indent=2) + '\n')

def load_csv(path, ids):
    frame = pd.read_csv(path, dtype={'item_id':str}).set_index('item_id')
    cols = ['p_'+x for x in TARGET_COLUMNS]
    if not frame.index.is_unique or not set(ids).issubset(frame.index) or not set(cols).issubset(frame):
        raise ValueError(f'probability source ID/column mismatch: {path}')
    p = frame.loc[ids, cols].to_numpy(np.float64)
    if p.shape != (len(ids), 11) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError(f'invalid probability values: {path}')
    return p

def defect_crossfit(y, p, splits, frozen_quality, ids):
    binary = np.zeros((len(y), 11), np.int8); binary[:,10] = frozen_quality
    records=[]
    for fit, valid in splits:
        thresholds = optimize_thresholds(y[fit,:10], p[fit,:10])
        binary[valid,:10] = p[valid,:10] >= thresholds
        records.append({'fit_rows':int(len(fit)), 'valid_rows':int(len(valid)),
                        'fit_ids':ids[fit].astype(str).tolist(), 'valid_ids':ids[valid].astype(str).tolist(),
                        'defect_thresholds':thresholds.tolist()})
    return binary, records

def weighted_score_from_counts(y, binary, counts):
    """Exact weighted-row equivalent of competition_score for bootstrap draws."""
    weights = counts.astype(np.float64)
    truth = y.astype(bool); pred = binary.astype(bool)
    def f1(j):
        tp=weights[truth[:,j]&pred[:,j]].sum(); fp=weights[~truth[:,j]&pred[:,j]].sum(); fn=weights[truth[:,j]&~pred[:,j]].sum()
        return 0. if 2*tp+fp+fn == 0 else 2*tp/(2*tp+fp+fn)
    q=f1(10); support=np.array([weights[truth[:,j]].sum() for j in range(10)])
    fs=np.array([f1(j) for j in range(10)])
    artefact=0. if support.sum()==0 else float((support*fs).sum()/support.sum())
    return 10*(q+artefact)

def assert_metric_parity(y, binary):
    rng=np.random.default_rng(1027)
    for draw in [np.ones(len(y), dtype=np.int64), np.bincount(rng.integers(0,len(y),len(y)), minlength=len(y))]:
        idx=np.repeat(np.arange(len(y)), draw)
        expected=competition_score(y[idx],binary[idx])['score']
        actual=weighted_score_from_counts(y,binary,draw)
        if abs(expected-actual)>1e-12: raise AssertionError(f'bootstrap metric parity failure: {expected} {actual}')

def details(y, raw, binary, baseline_binary):
    support=y[:,:10].sum(0); total=support.sum(); out={}
    for j,name in enumerate(TARGET_COLUMNS):
        f=float(f1_score(y[:,j],binary[:,j],zero_division=0)); base=float(f1_score(y[:,j],baseline_binary[:,j],zero_division=0))
        out[name]={'support':int(support[j]) if j<10 else int(y[:,j].sum()), 'f1':f, 'baseline_f1':base,
                   'AP':float(average_precision_score(y[:,j],raw[:,j])),
                   'contribution_delta':float(10*support[j]/total*(f-base)) if j<10 else 0.}
    return out

def bootstrap(y, candidate, baseline, seed, draws):
    rng=np.random.default_rng(seed); values=np.empty(draws)
    for k in range(draws):
        count=np.bincount(rng.integers(0,len(y),len(y)),minlength=len(y))
        values[k]=weighted_score_from_counts(y,candidate,count)-weighted_score_from_counts(y,baseline,count)
    return np.quantile(values,[.025,.975]).tolist()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,required=True); args=ap.parse_args(); cfg=json.loads(args.config.read_text()); out=Path(cfg['output'])
    if (out/'results.json').exists(): raise FileExistsError('fresh output required')
    labels=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id'); folds=pd.read_csv(cfg['folds'],dtype={'item_id':str}).set_index('item_id')
    if not labels.index.is_unique or not folds.index.is_unique or set(labels.index)!=set(folds.index): raise ValueError('label/fold ID mismatch')
    ids=labels.index[folds.loc[labels.index,'fold'].to_numpy()==0]
    if len(ids)!=3003: raise ValueError('expected fold0 rows')
    y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8); splits=calibration_splits(y)
    paths=[*cfg['production_sources'],cfg['production_bins'],cfg['text_predictions'],cfg['labels'],cfg['folds'],args.config,__file__,'src/metrics.py','scripts/evaluate_image_candidate.py']
    hashes={str(p):sha(p) for p in paths}
    prod=sum(w*load_csv(p,ids) for w,p in zip(cfg['production_weights'],cfg['production_sources']))
    stat=np.load(cfg['production_bins'],allow_pickle=False); stat_ids=stat['item_id'].astype(str); pos=pd.Index(stat_ids).get_indexer(ids)
    if len(stat_ids)!=3003 or len(set(stat_ids))!=3003 or (pos<0).any(): raise ValueError('production bins ID mismatch')
    reference=np.asarray(stat['prediction'][pos],np.int8)
    if reference.shape!=(3003,11) or not np.isin(reference,[0,1]).all(): raise ValueError('production bins invalid')
    base_binary, base_splits=defect_crossfit(y,prod,splits,reference[:,10],ids.to_numpy())
    if not np.array_equal(base_binary,reference): raise AssertionError('zero-weight production replay failed')
    assert_metric_parity(y,base_binary)
    text=np.load(cfg['text_predictions'],allow_pickle=False); text_ids=text['item_id'].astype(str); tpos=pd.Index(text_ids).get_indexer(ids)
    if len(text_ids)!=8964 or len(set(text_ids))!=8964 or (tpos<0).any(): raise ValueError('text prediction ID mismatch')
    raw={'item_id':ids.to_numpy(str),'production_baseline':prod}; saved={'item_id':ids.to_numpy(str),'baseline':base_binary}
    records=[]; base_metrics=competition_score(y,base_binary)
    names={'all_three':[TARGET_COLUMNS.index(x) for x in cfg['selected_labels']], **{x:[TARGET_COLUMNS.index(x)] for x in cfg['selected_labels']}}
    for seed in cfg['seeds']:
      expert=np.asarray(text[f'text_p_{seed}'][tpos],np.float64)
      if expert.shape!=(3003,11) or not np.isfinite(expert).all() or (expert<0).any() or (expert>1).any(): raise ValueError('text probability invalid')
      for weight in cfg['weights']:
       for arm,js in names.items():
        candidate=prod.copy(); candidate[:,js]=(1-weight)*prod[:,js]+weight*expert[:,js]; candidate[:,10]=prod[:,10]
        binary, split_records=defect_crossfit(y,candidate,splits,reference[:,10],ids.to_numpy())
        if not np.array_equal(binary[:,10],reference[:,10]): raise AssertionError('quality changed')
        untouched=np.setdiff1d(np.arange(10),np.asarray(js))
        if not np.array_equal(candidate[:,untouched],prod[:,untouched]): raise AssertionError('nonselected raw defect changed')
        metric=competition_score(y,binary); key=f'{arm}_w{weight:.2f}_seed{seed}'
        raw[key]=candidate; saved[key]=binary
        records.append({'seed':seed,'weight':weight,'arm':arm,'selected_labels':[TARGET_COLUMNS[j] for j in js],
          'metrics':metric,'delta_from_zero':metric['score']-base_metrics['score'],'quality_binary_exact':True,
          'per_label':details(y,candidate,binary,base_binary),'split_records':split_records,
          'conditional_bootstrap95':bootstrap(y,binary,base_binary,cfg['bootstrap_seed']+seed+round(weight*1000)+len(js),cfg['bootstrap_draws'])})
    if hashes!={str(p):sha(p) for p in paths}: raise ValueError('input changed during run')
    out.mkdir(parents=True,exist_ok=True); np.savez_compressed(out/'raw_probabilities.npz',**raw); np.savez_compressed(out/'crossfit_binaries.npz',**saved)
    save(out/'results.json',{'run_id':cfg['run_id'],'status':'completed','scope':'reused fold0 exploratory crossfit; no model training or weight selection','rows':3003,'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'zero_weight_replay':{'binary_exact_stat10_defects_only':True,'quality_exact':True,'metrics':base_metrics,'split_records':base_splits},'fixed_recipe':{'production_weights':cfg['production_weights'],'expert_weights':cfg['weights'],'selected_labels':cfg['selected_labels']},'bootstrap':{'draws':cfg['bootstrap_draws'],'metric_parity_checked':True},'records':records,'source_sha256':hashes,'artifacts':{'raw_probabilities':str(out/'raw_probabilities.npz'),'crossfit_binaries':str(out/'crossfit_binaries.npz')},'limitation':'The fold0 rows, thresholds, and fixed labels are reused development evidence. Seeds share rows and are not independent datasets; this is not independent confirmation or an LB estimate.'})
if __name__=='__main__': main()
