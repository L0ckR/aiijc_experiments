"""CPU-only frozen warm-checkpoint control; no fitting or scaler refit."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency
from src.nested_seven_contract import ids_sha256
from src.tabular_pipeline import assemble,cleaned_geometry
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
SEEDS=(42,43)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def read_ids(p):
 x=pd.read_csv(p,dtype={'item_id':str},usecols=['item_id'])['item_id'].astype(str).tolist()
 if len(x)!=len(set(x)):raise ValueError('duplicate IDs')
 return x
def get_labels(p,ids):
 t=pd.read_csv(p,dtype={'item_id':str},usecols=['item_id',*TARGET_COLUMNS]).set_index('item_id')
 if t.index.duplicated().any() or set(ids)-set(t.index):raise ValueError('label coverage')
 y=t.loc[ids,TARGET_COLUMNS].to_numpy()
 if y.shape!=(len(ids),11) or not np.isin(y,[0,1]).all():raise ValueError('binary labels')
 return y.astype(np.int8)
def same_preprocessing(checkpoint_state, source_state):
    keys={'columns','median','mean','std','dropped','kind','fit_ids_sha256'}
    if set(checkpoint_state)!=keys or set(source_state)!=keys:
        return False
    if checkpoint_state['columns']!=source_state['columns'] or checkpoint_state['dropped']!=source_state['dropped'] or checkpoint_state['kind']!=source_state['kind'] or checkpoint_state['fit_ids_sha256']!=source_state['fit_ids_sha256']:
        return False
    return all(np.array_equal(np.asarray(checkpoint_state[k]),np.asarray(source_state[k])) for k in ('median','mean','std'))

def predict(model,views,geo):
 model.eval();out=[]
 with torch.inference_mode():
  for i in range(0,len(views),64):out.append(torch.sigmoid(model(views[i:i+64],geo[i:i+64])).cpu().numpy())
 p=np.concatenate(out).astype(np.float32)
 if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('raw probability range')
 return p
def measure(y,p,b,recipe):
 r=enforce_quality_consistency(p,recipe['quality']['alpha'],recipe['quality']['rule'])
 return {'score':competition_score(y,b),'raw_ap':average_precision_score(y,p,average=None).tolist(),'reconciled_ap':average_precision_score(y,r,average=None).tolist(),'f1':f1_score(y,b,average=None,zero_division=0).tolist(),'tp':((y==1)&(b==1)).sum(0).astype(int).tolist(),'fp':((y==0)&(b==1)).sum(0).astype(int).tolist(),'fn':((y==1)&(b==0)).sum(0).astype(int).tolist()}
def validate(cfg,path):
 if cfg['config_path']!=str(path) or cfg['seeds']!=list(SEEDS) or cfg['threads']!=2 or cfg['interop_threads']!=1 or cfg['batch_size']!=64:raise ValueError('fixed evaluator contract')
 req={'scripts/evaluate_dino_large_warm_control_r01.py','src/frozen_view_head_v2.py','src/frozen_view_head.py','src/block_calibration_v2.py','src/calibration_thresholds.py','src/metrics.py','src/config.py','src/nested_seven_contract.py','src/tabular_pipeline.py','scripts/evaluate_dino_dense_depth_extended.py',cfg['manifest'],cfg['labels'],cfg['data_root']+'/train_features.csv',cfg['data_root']+'/train_topology.csv',cfg['data_root']+'/train_stat_v1.csv',cfg['dino_cache'],cfg['dino_ids'],cfg['source_config'],cfg['source_preprocessing'],*(cfg['warm_models'][str(s)] for s in SEEDS),*(cfg['source_predictions'][str(s)][d] for s in SEEDS for d in ('last4','all12'))}
 if set(cfg['input_sha256'])!=req:raise ValueError('input pin set')
 for p,h in cfg['input_sha256'].items():
  if sha(p)!=h:raise ValueError('changed input '+p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args();cfg=json.loads(args.config.read_text());validate(cfg,args.config)
 out=Path(cfg['output'])
 if out.exists():raise FileExistsError('fresh output required')
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 source_cfg=json.loads(Path(cfg['source_config']).read_text()); parts=json.loads(Path(cfg['manifest']).read_text())['parts']; cal=list(map(str,parts['calibration']['ids']))
 allids=read_ids(cfg['labels']); ref_ids=None; source={}
 # Saved source predictions establish exact cal500/held3003 schema before any target labels are read.
 for seed in SEEDS:
  for depth,name in ((4,'last4'),(12,'all12')):
   with np.load(cfg['source_predictions'][str(seed)][name],allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
   ids=x['item_id'].astype(str).tolist()
   if len(ids)!=3503 or ids[:500]!=cal or x['probability'].shape!=(3503,11) or x['prediction'].shape!=(3503,11) or not np.isfinite(x['probability']).all() or (x['probability']<0).any() or (x['probability']>1).any() or not np.isin(x['prediction'],[0,1]).all():raise ValueError('saved source schema')
   if ref_ids is None:ref_ids=ids
   elif ids!=ref_ids:raise ValueError('source ID mismatch')
   source[(seed,name)]=x
 held=ref_ids[500:]; fit=[x for x in allids if x not in set(ref_ids)]
 if len(allids)!=8964 or len(set(ref_ids))!=3503 or len(cal)!=500 or len(held)!=3003 or len(fit)!=5461 or len(set(cal)&set(held)) or len(set(fit)&set(ref_ids)) or set(ref_ids)|set(fit)!=set(allids):raise ValueError('large partition/union')
 cache_ids=read_ids(cfg['dino_ids']);loc=pd.Index(cache_ids).get_indexer(ref_ids)
 if (loc<0).any():raise ValueError('cache IDs')
 v=np.asarray(np.load(cfg['dino_cache'],mmap_mode='r')[loc],np.float32)
 if v.shape!=(3503,6,1536) or not np.isfinite(v).all():raise ValueError('cache shape')
 n=np.linalg.norm(v,axis=-1,keepdims=True)
 if (n<=0).any():raise ValueError('cache norm')
 views=torch.from_numpy(v)
 source_preprocessing=json.loads(Path(cfg['source_preprocessing']).read_text())
 if not same_preprocessing(torch.load(Path(cfg['warm_models']['42']),map_location='cpu',weights_only=False)['preprocessing'], source_preprocessing):raise ValueError('source preprocessing numeric mismatch')
 frame=cleaned_geometry(assemble(Path(cfg['data_root']),'train')[0]);out.mkdir(parents=True);raw={'item_id':np.asarray(ref_ids,dtype='U36')};records=[]
 for seed in SEEDS:
  ck_path=Path(cfg['warm_models'][str(seed)]); ck=torch.load(ck_path,map_location='cpu',weights_only=False)
  if set(ck)!= {'model','preprocessing','train_ids','seed','precision_contract'} or ck['seed']!=seed or ck['train_ids']!=fit or len(ck['train_ids'])!=5461:raise ValueError('warm checkpoint lineage')
  sc=ck['preprocessing']
  if sc.get('kind')!='all_cleaned_fit_only' or sc.get('fit_ids_sha256')!=ids_sha256(fit) or not same_preprocessing(sc,source_preprocessing):raise ValueError('warm preprocessing fit identity')
  if ck.get('precision_contract')!=cfg['expected_precision_contract']:raise ValueError('warm precision contract')
  geo=torch.from_numpy(transform_geometry(frame,ref_ids,sc));model=FrozenViewHeadV2(image_dim=1536,geometry_dim=766,targets=11,width=256);model.load_state_dict(ck['model'],strict=True)
  p=predict(model,views,geo);reloaded=FrozenViewHeadV2(image_dim=1536,geometry_dim=766,targets=11,width=256);reloaded.load_state_dict(torch.load(ck_path,map_location='cpu',weights_only=False)['model'],strict=True);replay=predict(reloaded,views,geo);err=float(np.abs(p-replay).max())
  if err!=0.:raise AssertionError('exact CPU checkpoint reload')
  raw[f'warm_seed{seed}_raw']=p;records.append({'seed':seed,'checkpoint':str(ck_path),'checkpoint_sha256':sha(ck_path),'fit_ids_sha256':ids_sha256(fit),'preprocessing_fit_ids_sha256':sc['fit_ids_sha256'],'reload_max_abs':err})
 rawp=out/'raw_two_warm_before_calibration_labels.npz';np.savez_compressed(rawp,**raw);dump(out/'raw_complete_before_calibration_labels.json',{'rows':3503,'ordered_ids_sha256':ids_sha256(ref_ids),'raw_sha256':sha(rawp),'records':records,'config_sha256':sha(args.config)})
 # Calibration labels enter only after both warm raw/reload records are durable.
 ycal=get_labels(cfg['labels'],cal); recipes=[];bins={'item_id':raw['item_id']}
 for seed in SEEDS:
  p=raw[f'warm_seed{seed}_raw'];r=fit_block_calibration_v2(ycal,p[:500],p[:500,:10]);bins[f'warm_seed{seed}_binary']=apply_block_calibration_v2(p,p[:,:10],r);recipes.append({'seed':seed,'recipe':r})
 binp=out/'recipes_binaries_before_held_labels.npz';np.savez_compressed(binp,**bins);recipep=out/'calibration_recipes.json';dump(recipep,recipes);dump(out/'frozen_before_held_labels.json',{'raw_sha256':sha(rawp),'binaries_sha256':sha(binp),'recipes_sha256':sha(recipep),'records':records})
 # Held labels enter only after both newly fit cal500 recipes and all bins are frozen.
 y=get_labels(cfg['labels'],held);metrics={};comparisons=[]
 for seed in SEEDS:
  recipe=next(x['recipe'] for x in recipes if x['seed']==seed); warm=measure(y,raw[f'warm_seed{seed}_raw'][500:],bins[f'warm_seed{seed}_binary'][500:],recipe);metrics[f'warm_seed{seed}']=warm
  for name in ('last4','all12'):
   src=source[(seed,name)];base_score=competition_score(y,src['prediction'][500:]);comparisons.append({'seed':seed,'comparison':f'warm_minus_{name}_saved_source_binary','score_delta':warm['score']['score']-base_score['score'],'quality_f1_delta':warm['score']['quality_f1']-base_score['quality_f1'],'artefacts_f1_delta':warm['score']['artefacts_f1']-base_score['artefacts_f1'],'saved_source_score':base_score})
 frozen=json.loads((out/'frozen_before_held_labels.json').read_text())
 if sha(rawp)!=frozen['raw_sha256'] or sha(binp)!=frozen['binaries_sha256'] or sha(recipep)!=frozen['recipes_sha256']:raise ValueError('staged artifact altered')
 payload=dict(raw);payload.update({k:v for k,v in bins.items() if k!='item_id'});np.savez_compressed(out/'predictions.npz',**payload)
 dump(out/'results.json',{'status':'completed','rows_calibration':500,'rows_held':3003,'records':records,'warm_metrics':metrics,'comparisons_saved_source':comparisons,'raw_sha256':sha(rawp),'binaries_sha256':sha(binp),'config_sha256':sha(args.config),'input_sha256':cfg['input_sha256'],'limitations':['Warm checkpoint is a frozen-head cached-DINO control; comparison with image fine-tuning is not an isolated update effect because numerical paths/cache/backbone provenance differ.','Same calibration500 fixed block-v2 family, but warm recipes are newly fit once on that fixed calibration set; no seed/threshold selection.','Held data have development history; no promotion, refit, blend, test inference or submission.']})
if __name__=='__main__':main()
