import hashlib,json
from pathlib import Path
import sys
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
ROOT=Path(__file__).resolve().parents[5];RUN=ROOT/'experiments/dino/reports/20260910_component_zero_visual_control_r01';sys.path.insert(0,str(ROOT))
from src.block_calibration_v2 import apply_block_calibration_v2
from src.metrics import competition_score,enforce_quality_consistency
from src.config import TARGET_COLUMNS
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fast(y,b):
 tp=((y==1)&(b==1)).sum(0);fp=((y==0)&(b==1)).sum(0);fn=((y==1)&(b==0)).sum(0);v=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(11),where=2*tp+fp+fn!=0);w=y[:,:10].sum(0);return 10*(v[-1]+np.dot(v[:10],w)/w.sum())
def boot(y,a,b,seed):
 rng=np.random.default_rng(seed);d=[]
 for _ in range(2000):
  ix=rng.integers(0,len(y),len(y));d.append(fast(y[ix],b[ix])-fast(y[ix],a[ix]))
 return {'replicates':2000,'seed':seed,'mean':float(np.mean(d)),'ci95':np.quantile(d,[.025,.975]).tolist(),'conditional_on_fixed_predictions':True}
c=json.loads((RUN/'config.json').read_text());primary=json.loads((RUN/'output/results.json').read_text());existing=json.loads((ROOT/c['existing_results']).read_text())
for p,h in c['input_sha256'].items():assert sha(ROOT/p)==h,p
parts=json.loads((ROOT/c['manifest']).read_text())['parts'];train,cal,screen=[parts[k]['ids'] for k in ('train','calibration','screen')];evalids=cal+screen
labels=pd.read_csv(ROOT/c['labels'],dtype={'item_id':str}).set_index('item_id');y=labels.loc[screen,TARGET_COLUMNS].to_numpy('i1');pred={};records=[]
old={(x['arm'],x['seed']):x for x in existing['records']}
for seed in (42,43):
 init=sha(ROOT/c['existing_models']/f'initial_{seed}.pt');assert init==old[('control',seed)]['initial_sha256']==old[('candidate',seed)]['initial_sha256']
 assert sha(ROOT/c['existing_output']/f'control_{seed}_orders.json')==sha(ROOT/c['existing_output']/f'candidate_{seed}_orders.json')
 for arm in ('control','candidate'):
  with np.load(ROOT/c['existing_output']/f'{arm}_{seed}_predictions.npz',allow_pickle=False) as z:ids=z['item_id'].astype(str);p=z['probability'];b=z['prediction'].astype('i1')
  assert np.array_equal(ids,np.asarray(valid:=evalids));pred[(seed,arm)]=b[500:]
 for row in primary['records']:
  if row['seed']!=seed:continue
  ck=torch.load(ROOT/row['checkpoint'],map_location='cpu',weights_only=False);assert ck['seed']==seed and ck['arm']=='zero' and ck['fit_ids']==train and ck['initial_sha256']==init and ck['updates']==1000
  with np.load(RUN/'output'/f'zero_{seed}_predictions.npz',allow_pickle=False) as z:ids=z['item_id'].astype(str);p=z['probability'];rp=z['replay_probability'];b=z['prediction'].astype('i1')
  assert np.array_equal(ids,np.asarray(evalids)) and np.array_equal(p,rp)
  recipe=json.loads((RUN/'output'/f'zero_{seed}_calibration.json').read_text());assert np.array_equal(apply_block_calibration_v2(p,p[:,:10],recipe),b)
  m=competition_score(y,b[500:]);assert m==row['screen']['score'];q=recipe['quality'];recon=enforce_quality_consistency(p[500:].astype('f8'),q['alpha'],q['rule']);assert average_precision_score(y,p[500:],average=None).tolist()==row['screen']['raw_ap'] and average_precision_score(y,recon,average=None).tolist()==row['screen']['reconciled_ap']
  pred[(seed,'zero')]=b[500:];records.append({'seed':seed,'checkpoint_sha256':sha(ROOT/row['checkpoint']),'probability_replay_exact':True,'binary_metrics_ap_exact':True,'initial_and_orders_matched':True})
contrasts={}
for seed in (42,43):
 contrasts[str(seed)]={}
 for arm in ('control','candidate'):
  a,b=pred[(seed,'zero')],pred[(seed,arm)];contrasts[str(seed)][arm+'_minus_zero']={'score_delta':fast(y,b)-fast(y,a),'bootstrap':boot(y,a,b,20260910+seed+(0 if arm=='control' else 100))}
result={'status':'passed','rows_replayed':1521,'records':records,'contrasts':contrasts,'arm_semantics':{'zero':'organizer RGB + geometry/relations/masks; zero extra group visual tokens','control':'native whole-object gray group tokens','candidate':'own-sphere component gray group tokens'},'limitations':'Fixed reused screen, existing whole/part references were not retrained; conditional paired bootstrap.'}
(RUN/'independent_audit/results.json').write_text(json.dumps(result,indent=2)+'\n')
