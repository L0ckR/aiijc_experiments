"""Independent fixed-prediction replay, no training or threshold search."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from src.metrics import enforce_quality_consistency,competition_score
from src.config import TARGET_COLUMNS
root=Path('reports/single19_topology_gate');manifest=json.loads((root/'manifest.json').read_text())
expected=manifest['parts']['calibration']['ids']+manifest['parts']['screen']['ids'];ncal=len(manifest['parts']['calibration']['ids'])
labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[expected,TARGET_COLUMNS].to_numpy();y=labels[ncal:]
runs={};predictions={};hashes={}
for seed in [42,43]:
 for arm in ['zero','noedges','adjacency']:
  path=root/f'{arm}_{seed}.npz';hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
  with np.load(path,allow_pickle=False) as z:
   assert z['ids'].tolist()==expected and np.array_equal(z['labels'],labels)
   p=z['probabilities'];assert p.shape==labels.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
   decisions=enforce_quality_consistency(p[ncal:],float(z['quality_alpha']),str(z['quality_rule']))>=z['thresholds']
   predictions[arm,seed]=decisions
   runs[f'{arm}_{seed}']={'metrics':competition_score(y,decisions),'quality_ap':float(average_precision_score(y[:,-1],p[ncal:,-1]))}
comparisons={}
for control in ['zero','noedges']:
 rng=np.random.default_rng(2026);boot=[]
 for _ in range(200):
  ix=rng.integers(0,len(y),len(y));boot.append([competition_score(y[ix],predictions['adjacency',s][ix])['score']-competition_score(y[ix],predictions[control,s][ix])['score'] for s in [42,43]])
 boot=np.array(boot);deltas=[runs[f'adjacency_{s}']['metrics']['score']-runs[f'{control}_{s}']['metrics']['score'] for s in [42,43]]
 comparisons['adjacency_minus_'+control]={'seed_deltas':deltas,'seed_ci95':np.quantile(boot,[.025,.975],axis=0).T.tolist(),'mean_delta':float(np.mean(deltas)),'mean_ci95':np.quantile(boot.mean(1),[.025,.975]).tolist(),'quality_ap_deltas':[runs[f'adjacency_{s}']['quality_ap']-runs[f'{control}_{s}']['quality_ap'] for s in [42,43]]}
c=comparisons['adjacency_minus_zero'];advance=c['mean_delta']>=.15 and min(c['seed_deltas'])>0 and min(c['quality_ap_deltas'])>=0
assert not advance
original=json.loads((root/'paired_audit.json').read_text())
for i,s in enumerate([42,43]):
 for control in ['zero','noedges']:assert abs(original['pairs'][i]['adjacency_minus_'+control]-comparisons['adjacency_minus_'+control]['seed_deltas'][i])<1e-12
report={'runs':runs,'comparisons':comparisons,'advance':bool(advance),'prediction_sha256':hashes,'note':'All arms matched within this gate; historical standalone zero may differ due to RNG consumed by branch initialization. Bootstrap resamples same screen rows jointly over seeds, with fixed saved calibration; no training/calibration uncertainty and no pristine holdout claim.'}
out=Path('reports/single19_topology_independent_saved_audit.json')
with out.open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
out.chmod(0o444);print(json.dumps({'comparisons':comparisons,'advance':bool(advance)},indent=2))
