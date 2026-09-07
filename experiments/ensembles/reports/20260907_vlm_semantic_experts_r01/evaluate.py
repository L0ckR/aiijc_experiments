"""Posthoc AP-selected semantic experts with all untouched binary outputs fixed."""
import itertools,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency,optimize_thresholds
out=Path(__file__).resolve().parent;source=Path('experiments/image_backbones/reports/20260907_vlm_semantic_head_screen_r01')
names=['abstract','partial','set','simple'];subsets=[(n,) for n in names]+list(itertools.combinations(names,2))+[tuple(names)];runs=[]
for seed in [42,43]:
 candidate=np.load(source/f'conditioned_{seed}.npz');y=candidate['labels'];p=candidate['probabilities'];threshold=optimize_thresholds(y[:500],p[:500])
 for control in ['zero','baseline']:
  z=np.load(source/f'{control}_{seed}.npz');assert np.array_equal(candidate['ids'],z['ids']);assert np.array_equal(y,z['labels'])
  base=enforce_quality_consistency(z['probabilities'][500:],float(z['alpha']),str(z['rule']))>=z['thresholds'];baseline=competition_score(y[500:],base)
  for subset in subsets:
   indices=[TARGET_COLUMNS.index('OUTPUT:'+n) for n in subset];binary=base.copy();binary[:,indices]=p[500:,indices]>=threshold[indices];untouched=[i for i in range(11) if i not in indices];assert np.array_equal(binary[:,untouched],base[:,untouched])
   metrics=competition_score(y[500:],binary);arm='+'.join(subset);runs.append({'seed':seed,'control':control,'subset':list(subset),'metrics':metrics,'baseline_metrics':baseline,'delta':metrics['score']-baseline['score'],'quality_fixed':True,'thresholds':threshold[indices].tolist()})
   np.savez_compressed(out/f'{control}_{arm}_{seed}.npz',ids=z['ids'][500:],labels=y[500:],predictions=binary)
summary=[]
for control in ['zero','baseline']:
 for subset in subsets:
  rr=[r for r in runs if r['control']==control and r['subset']==list(subset)];d=[r['delta'] for r in rr];summary.append({'control':control,'subset':list(subset),'deltas':d,'mean_delta':float(np.mean(d)),'positive_both':bool(min(d)>0)})
result={'posthoc':True,'selection':'Four labels selected from prior screen AP improvements; all singles, all six pairs, and fixed all-four combination. No independent validation or subset selection claim.','protocol':'Candidate per-label thresholds fit calibration500 only; all untouched control binary decisions including consistency-adjusted quality held exact. Screen1021 reused.','baseline_context':'baseline arm is current metric-weighted-loss FrozenViewHead, score13.325875/13.619748; not historical BCE13.625639/13.546130. Matchedzero is expanded VLM-conditioning zero arm.','runs':runs,'summary':summary};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary))
