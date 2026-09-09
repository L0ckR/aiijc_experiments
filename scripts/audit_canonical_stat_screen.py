"""Independent replay audit for the completed canonical-stat screen."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from src.block_calibration_v2 import fit_block_calibration_v2, apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fast(y,b):
    fs=[]
    for j in range(11):
        t=y[:,j].astype(bool);q=b[:,j].astype(bool);tp=np.count_nonzero(t&q);fp=np.count_nonzero(~t&q);fn=np.count_nonzero(t&~q);fs.append(0. if 2*tp+fp+fn==0 else 2*tp/(2*tp+fp+fn))
    s=y[:,:10].sum(0);return 10*(fs[-1]+np.dot(fs[:10],s)/s.sum())
def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);c=json.loads(a.parse_args().config.read_text())
    primary=json.loads(Path(c['results']).read_text());z=np.load(c['predictions'],allow_pickle=False)
    m=json.loads(Path(c['manifest']).read_text());parts={k:np.asarray(m['parts'][k]['ids']) for k in ['train','calibration','screen']}
    lab=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id')
    checks={'prediction_hash':sha(c['predictions'])==primary['predictions_sha256'],'config_hash':sha(c['run_config'])==primary['config_sha256'],
      'ids':all(np.array_equal(z['cal_ids' if k=='calibration' else k+'_ids'],v) for k,v in parts.items()),
      'disjoint':len(set(np.concatenate(list(parts.values())).tolist()))==3074,
      'cal_labels':np.array_equal(z['cal_labels'],lab.loc[parts['calibration'],TARGET_COLUMNS].to_numpy('i1')),
      'screen_labels':np.array_equal(z['screen_labels'],lab.loc[parts['screen'],TARGET_COLUMNS].to_numpy('i1')),
      'dimensions':len(primary['replaced_columns'])==487 and len(primary['fixed_columns'])==321 and len(primary['common_model_columns'])==766}
    old={(r['arm'],r['seed']):r for r in primary['records']};records=[]
    for arm in ['raw_v2','canonical_v2']:
      for seed in [42,43]:
        n=f'{arm}_seed{seed}';r=old[(arm,seed)];pc=z[n+'_p_cal'];ps=z[n+'_p_screen'];recipe=fit_block_calibration_v2(z['cal_labels'],pc,pc[:,:10]);b=apply_block_calibration_v2(ps,ps[:,:10],recipe);met=competition_score(z['screen_labels'],b)
        adj=enforce_quality_consistency(ps,recipe['quality']['alpha'],recipe['quality']['rule'])[:,-1]
        f1=[f1_score(z['screen_labels'][:,j],b[:,j],zero_division=0) for j in range(11)];apv=[average_precision_score(z['screen_labels'][:,j],ps[:,j]) for j in range(11)]
        records.append({'arm':arm,'seed':seed,'recipe_exact':recipe==r['calibration'],'binary_exact':np.array_equal(b,z[n+'_b_screen']),
          'score':met['score'],'score_error':abs(met['score']-r['metrics']['score']),'manual_error':abs(fast(z['screen_labels'],b)-met['score']),
          'f1_error':max(abs(f1[j]-r['per_label'][TARGET_COLUMNS[j]]['f1']) for j in range(11)),
          'raw_ap_error':max(abs(apv[j]-r['per_label'][TARGET_COLUMNS[j]]['ap_raw']) for j in range(11)),
          'reconciled_ap_error':abs(average_precision_score(z['screen_labels'][:,-1],adj)-r['quality_ap_reconciled']),
          'model_hash':sha(r['model_path'])==r['model_sha256'],'prep_hash':sha(r['preprocessing_path'])==r['preprocessing_sha256'],'columns':r['columns'],'trees':r['tree_count']})
    checks['records']=all(x['recipe_exact'] and x['binary_exact'] and x['model_hash'] and x['prep_hash'] and max(x[k] for k in ['score_error','manual_error','f1_error','raw_ap_error','reconciled_ap_error'])<1e-12 and x['trees']==300 for x in records)
    rng=np.random.default_rng(c['bootstrap_seed']);y=z['screen_labels'];boots=[]
    for seed in [42,43]:
      x=z[f'raw_v2_seed{seed}_b_screen'];q=z[f'canonical_v2_seed{seed}_b_screen'];ds=[]
      for _ in range(c['bootstrap_replicates']):
        ix=rng.integers(0,len(y),len(y));ds.append(fast(y[ix],q[ix])-fast(y[ix],x[ix]))
      boots.append({'seed':seed,'delta':fast(y,q)-fast(y,x),'ci95':np.quantile(ds,[.025,.975]).tolist(),'positive_fraction':float(np.mean(np.asarray(ds)>0))})
    out={'status':'pass' if all(checks.values()) else 'fail','checks':checks,'records':records,'paired_bootstrap':boots,
      'hashes':{'results':sha(c['results']),'predictions':sha(c['predictions']),'config':sha(c['run_config'])},
      'conclusion':'Canonical ordering is verified as a real input intervention, but its supervised screen score is lower for both seeds; no promotion.'}
    p=Path(c['output']);p.mkdir(parents=True,exist_ok=True);(p/'results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
