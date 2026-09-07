import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from src.metrics import optimize_thresholds,enforce_quality_consistency,competition_score
from src.config import TARGET_COLUMNS
out=Path(__file__).resolve().parent;source=Path('experiments/geometry/reports/20260907_trellis_head_screen_r01');runs=[]
for seed in [42,43]:
 z=np.load(source/f'zero_{seed}.npz');t=np.load(source/f'trellis_{seed}.npz');assert np.array_equal(z['ids'],t['ids'])
 y=z['labels'];base=enforce_quality_consistency(z['probabilities'][500:],float(z['alpha']),str(z['rule']))>=z['thresholds'];baseline=competition_score(y[500:],base)
 for names in [('simple',),('scale',),('simple','scale')]:
  indices=[TARGET_COLUMNS.index('OUTPUT:'+name) for name in names];threshold=optimize_thresholds(y[:500,indices],t['probabilities'][:500,indices]);pred=base.copy();pred[:,indices]=t['probabilities'][500:,indices]>=threshold
  assert np.array_equal(pred[:,-1],base[:,-1]);remaining=[i for i in range(11) if i not in indices];assert np.array_equal(pred[:,remaining],base[:,remaining])
  metrics=competition_score(y[500:],pred);arm='+'.join(names);runs.append({'seed':seed,'arm':arm,'baseline':baseline,'metrics':metrics,'delta_score':metrics['score']-baseline['score'],'thresholds':threshold.tolist(),'quality_binary_identical':True})
  np.savez_compressed(out/f'{arm}_{seed}.npz',ids=z['ids'][500:],labels=y[500:],predictions=pred)
result={'posthoc':True,'selection':'simple/scale chosen using previous screen AP deltas; descriptive development ablation, not independent validation','calibration':'500 rows for each replaced label threshold; all other binary outputs including quality retain original calibrated zero head decisions','runs':runs};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
