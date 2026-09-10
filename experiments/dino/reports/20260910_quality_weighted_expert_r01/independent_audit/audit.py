"""Independent saved-artifact audit of quality-weighted expert r02."""
import argparse, hashlib, json
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score

ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.calibration_thresholds import optimize_f1_thresholds

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def stats(y,p,b):
 y=np.asarray(y,dtype=np.uint8);b=np.asarray(b,dtype=np.uint8)
 return {'ap':float(average_precision_score(y,p)),'f1':float(f1_score(y,b,zero_division=0)),
         'tp':int(((y==1)&(b==1)).sum()),'fp':int(((y==0)&(b==1)).sum()),
         'fn':int(((y==1)&(b==0)).sum()),'tn':int(((y==0)&(b==0)).sum())}

def bootstrap(y,a,b,n,seed):
 rng=np.random.default_rng(seed);d=np.empty(n)
 for i in range(n):
  ix=rng.integers(0,len(y),len(y));d[i]=10*(f1_score(y[ix],b[ix],zero_division=0)-f1_score(y[ix],a[ix],zero_division=0))
 return {'replicates':n,'seed':seed,'score_delta_mean':float(d.mean()),'ci95':np.quantile(d,[.025,.975]).tolist(),'conditional_on_fixed_predictions':True}

def main(path):
 spec=json.loads(path.read_text());cfg=json.loads((ROOT/spec['run_config']).read_text());out=ROOT/cfg['output']
 assert sha(ROOT/spec['run_config'])==spec['run_config_sha256'] and sha(ROOT/spec['runner'])==spec['runner_sha256']
 assert sha(out/'results.json')==spec['results_sha256'] and sha(out/'predictions.npz')==spec['predictions_sha256'] and sha(out/'train_neighbors.npz')==spec['neighbors_sha256']
 primary=json.loads((out/'results.json').read_text());assert primary['status']=='completed' and primary['fits']==6
 with np.load(out/'predictions.npz',allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
 with np.load(out/'train_neighbors.npz',allow_pickle=False) as z:neighbors={k:z[k].copy() for k in z.files}
 assert len(neighbors['item_id'])==1553 and neighbors['neighbor_index'].shape==(1553,10)
 assert np.all((neighbors['neighbor_index']>=0)&(neighbors['neighbor_index']<1553))
 assert np.array_equal(neighbors['neighbor_item_id'],neighbors['item_id'][neighbors['neighbor_index']])
 assert not np.any(neighbors['neighbor_index']==np.arange(1553)[:,None])
 q=neighbors['train_quality'];weights={a:neighbors[a+'_weight'] for a in ('uniform','good_x2','rare_good')}
 assert np.all(weights['uniform']==1) and np.isclose(weights['good_x2'].mean(),1)
 assert np.isclose(weights['rare_good'][q==1].mean(),1) and np.all(weights['rare_good'][q==0]==1)
 records=[];by={};initial={};orders={}
 for row in primary['records']:
  seed,arm=row['seed'],row['arm'];ckp=ROOT/row['checkpoint'];assert sha(ckp)==row['checkpoint_sha256']
  ck=torch.load(ckp,map_location='cpu',weights_only=False);assert ck['seed']==seed and ck['arm']==arm and ck['training_ids']==neighbors['item_id'].astype(str).tolist()
  assert np.array_equal(ck['train_weight'],weights[arm]);assert ck['initial_sha256']==row['initial_sha256']
  initial.setdefault(seed,row['initial_sha256']);assert initial[seed]==row['initial_sha256']
  orders.setdefault(seed,row['orders_sha256']);assert orders[seed]==row['orders_sha256']
  p=data[f'{arm}_seed{seed}_p_screen'];b=data[f'{arm}_seed{seed}_b_screen'];splice=data[f'{arm}_seed{seed}_spliced_b_screen']
  threshold=float(optimize_f1_thresholds(data['cal_quality'][:,None],data[f'{arm}_seed{seed}_p_cal'][:,None])[0])
  assert threshold==row['threshold_recipe']['threshold'] and np.array_equal(b,(p>=threshold).astype(np.uint8))
  with np.load(ROOT/cfg[f'depth4_seed{seed}'],allow_pickle=False) as source:original=source['prediction'][500:].astype(np.uint8)
  assert np.array_equal(splice[:,:10],original[:,:10]) and np.array_equal(splice[:,-1],b)
  measured=stats(data['screen_quality'],p,b);assert measured['f1']==row['quality']['f1'] and measured['ap']==row['quality']['ap_raw']
  for k in ('tp','fp','fn'):assert measured[k]==row['quality'][k]
  records.append({'seed':seed,'arm':arm,'checkpoint_sha256':sha(ckp),'threshold_exact':True,'defect10_exact':True,'quality':measured})
  by[(seed,arm)]=b
 contrasts={}
 for seed in cfg['recipe']['seeds']:
  base=by[(seed,'uniform')];external=np.load(ROOT/cfg[f'depth4_seed{seed}'],allow_pickle=False)['prediction'][500:,-1]
  contrasts[str(seed)]={}
  for arm in ('good_x2','rare_good'):
   candidate=by[(seed,arm)];contrasts[str(seed)][arm+'_minus_uniform']={'score_delta':10*(f1_score(data['screen_quality'],candidate)-f1_score(data['screen_quality'],base)),
    'bootstrap':bootstrap(data['screen_quality'],base,candidate,spec['bootstrap_replicates'],spec['bootstrap_seed']+seed+(0 if arm=='good_x2' else 100))}
  contrasts[str(seed)]['uniform_minus_external_dino']={'score_delta':10*(f1_score(data['screen_quality'],base)-f1_score(data['screen_quality'],external)),'descriptive_external_control':True}
 result={'status':'passed','records':records,'neighbors_train_only_exact':True,'weight_normalization_exact':True,'same_initialization_and_orders_per_seed':True,'contrasts':contrasts,
 'primary_interpretation':'good_x2 and rare_good versus matched uniform; fixed conditional screen estimates.',
 'secondary_interpretation':'Historical depth4 DINO is external architecture/training control, not the causal weighting baseline.',
 'limitations':'Reused screen; paired bootstrap is conditional on fixed predictions and does not make seeds independent datasets.'}
 (path.parent/'results.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True,type=Path);a=p.parse_args();main(a.config)
