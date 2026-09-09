"""Independent saved-array audit of the completed localized-edge matched screen."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import average_precision_score,f1_score
from src.block_calibration_v2 import apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text())
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('pinned input changed '+p)
 result=json.loads(Path(c['results']).read_text());records={(r['seed'],r['arm']):r for r in result['records']}
 with np.load(c['predictions'],allow_pickle=False) as z:
  cal_ids=z['cal_ids'].astype(str);screen_ids=z['screen_ids'].astype(str);yc=z['cal_labels'].astype(np.int8);ys=z['screen_labels'].astype(np.int8)
  assert len(set(cal_ids))==500 and len(set(screen_ids))==1021 and not set(cal_ids)&set(screen_ids)
  audits=[]; binaries={}
  for seed in c['seeds']:
   for arm in c['arms']:
    r=records[seed,arm];pc=z[f'{arm}_p_cal_{seed}'];ps=z[f'{arm}_p_screen_{seed}'];b=z[f'{arm}_b_screen_{seed}']
    replay=apply_block_calibration_v2(ps,ps[:,:10],r['calibration']);assert np.array_equal(replay,b)
    met=competition_score(ys,b);assert all(abs(met[k]-r['metrics'][k])<1e-12 for k in met)
    q=r['calibration']['quality'];rq=enforce_quality_consistency(ps,q['alpha'],q['rule'])[:,-1]
    direct=float(average_precision_score(ys[:,-1],ps[:,-1]));reconciled=float(average_precision_score(ys[:,-1],rq))
    assert abs(direct-r['per_label'][TARGET_COLUMNS[-1]]['ap_raw'])<1e-12 and abs(reconciled-r['quality_ap_reconciled'])<1e-12
    assert sha(r['checkpoint'])==r['checkpoint_sha256'] and r['saved_model_max_abs_delta']==0 and r['optimizer_updates']==200
    audits.append({'seed':seed,'arm':arm,'metrics':met,'direct_quality_ap':direct,'reconciled_quality_ap':reconciled,'checkpoint_sha256':r['checkpoint_sha256']})
    binaries[seed,arm]=b
 rng=np.random.default_rng(c['bootstrap_seed']);paired=[]
 for seed in c['seeds']:
  control=binaries[seed,c['arms'][0]];candidate=binaries[seed,c['arms'][1]];delta=[]
  for _ in range(c['bootstrap']):
   ix=rng.integers(0,len(ys),len(ys));delta.append(competition_score(ys[ix],candidate[ix])['score']-competition_score(ys[ix],control[ix])['score'])
  per={label:float(f1_score(ys[:,j],candidate[:,j],zero_division=0)-f1_score(ys[:,j],control[:,j],zero_division=0)) for j,label in enumerate(TARGET_COLUMNS)}
  paired.append({'seed':seed,'score_delta':float(competition_score(ys,candidate)['score']-competition_score(ys,control)['score']),
                 'conditional_bootstrap95':np.quantile(delta,[.025,.975]).tolist(),'per_label_f1_delta':per})
 out={'status':'PASS','rows':1021,'cal_rows':500,'ids_disjoint_unique':True,'audits':audits,'paired':paired,
      'checkpoint_replay_scope':'Runner reported exact saved-model replay on cal++screen1; independent audit verifies checkpoint hashes and all saved-array calculations, without model forward reload.',
      'limitations':['Reused screen1021; conditional bootstrap fixes fitted heads/calibration and excludes training-seed uncertainty.','Two seeds disagree in total score; no production or LB gain is established.'],
      'config_sha256':sha(a.config),'runner_sha256':sha(__file__)}
 p=Path(c['output']);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['paired'],indent=2))
if __name__=='__main__':main()
