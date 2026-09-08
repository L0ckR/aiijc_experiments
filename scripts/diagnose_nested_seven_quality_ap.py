"""Additive quality-score diagnostics for a completed nested-seven evaluation."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import average_precision_score
from src.block_calibration_v2 import apply_block_calibration_v2
from src.metrics import competition_score, enforce_quality_consistency

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def reconcile(quality, recipe):
    q = recipe['quality']
    return enforce_quality_consistency(quality, q['alpha'], q['rule'])[:, -1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True,type=Path);ap.add_argument('--evaluation',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);a=ap.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    config=json.loads(a.config.read_text());plan=json.loads(Path(config['splits']).read_text());result=json.loads((a.evaluation/'results.json').read_text())
    arrays=np.load(a.evaluation/'predictions.npz',allow_pickle=False);y=arrays['labels'].astype(np.int8); ids=arrays['item_id'].astype(str).tolist();position={x:i for i,x in enumerate(ids)}
    records={(r['outer'],r['method']):r for r in result['per_outer']};methods=('baseline3','stack3','stack7');direct={m:np.empty(len(y)) for m in methods};adjusted={m:np.empty(len(y)) for m in methods}
    for outer in plan['outer_splits']:
        number=outer['outer']; held=outer['held_ids']; where=np.asarray([position[x] for x in held])
        for method in methods:
            recipe=records[number,method]['recipe'];hq=arrays[f'o{number}_{method}_held_q'];hd=arrays[f'o{number}_{method}_held_d']
            replay=apply_block_calibration_v2(hq,hd,recipe)
            if not np.array_equal(replay,arrays[f'{method}_binary'][where]): raise AssertionError('binary replay changed')
            direct[method][where]=hq[:,10];adjusted[method][where]=reconcile(hq,recipe)
    rows={}
    saved={}
    for method in methods:
        metric=competition_score(y,arrays[f'{method}_binary']);expected=result['pooled'][method]['metrics']
        if any(abs(metric[k]-expected[k])>1e-12 for k in metric):raise AssertionError('official score replay changed')
        rows[method]={'direct_quality_ap':float(average_precision_score(y[:,-1],direct[method])),'reconciled_quality_ap':float(average_precision_score(y[:,-1],adjusted[method])),'official_metrics_unchanged':True,'binary_exact':True}
        saved[method+'_direct_quality']=direct[method];saved[method+'_reconciled_quality']=adjusted[method]
    a.output.mkdir(parents=True);np.savez_compressed(a.output/'quality_scores.npz',item_id=np.asarray(ids,dtype=str),**saved)
    payload={'status':'completed','rows':len(y),'methods':rows,'source_sha256':{'runner':sha(__file__),'config':sha(a.config),'results':sha(a.evaluation/'results.json'),'predictions':sha(a.evaluation/'predictions.npz')},'note':'Posthoc diagnostics only; no fitting, threshold changes, or binary changes.'}
    (a.output/'quality_ap_addendum.json').write_text(json.dumps(payload,indent=2)+'\n')

if __name__=='__main__':main()
