"""Independent CPU completion audit for shaded-CLIP residual four-fit trial."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import enforce_quality_consistency
from src.nested_seven_contract import ids_sha256
from src.shaded_clip_residual_head import ShadedClipResidualHead
from src.tabular_pipeline import assemble,cleaned_geometry
SEEDS=(42,43);ARMS=('zero','shaded')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manual(y,b):
 assert y.shape==b.shape and b.dtype==np.int8 and np.isin(y,(0,1)).all() and np.isin(b,(0,1)).all()
 y=y.astype(bool);b=b.astype(bool);tp=(y&b).sum(0);fp=((~y)&b).sum(0);fn=(y&(~b)).sum(0);d=2*tp+fp+fn;f=np.divide(2*tp,d,out=np.zeros(11),where=d>0);s=y[:,:10].sum(0);a=float(f[:10]@s/s.sum());return {'quality_f1':float(f[10]),'artefacts_f1':a,'score':float(10*(f[10]+a))},f,tp,fp,fn
def bootstrap(y,a,b,n,seed):
 r=np.random.default_rng(seed);x=[]
 for _ in range(n):
  q=r.integers(0,len(y),len(y));x.append(manual(y[q],b[q])[0]['score']-manual(y[q],a[q])[0]['score'])
 return {'replicates':n,'bootstrap_seed':seed,'mean':float(np.mean(x)),'ci95':np.quantile(x,[.025,.975]).tolist(),'conditional_fixed_predictions':True}
def cache_rows(cache,idfile,w,width):
 ids=pd.read_csv(idfile,dtype={'item_id':str}).item_id.tolist();assert len(ids)==len(set(ids));ix=pd.Index(ids).get_indexer(w);assert (ix>=0).all();x=np.asarray(np.load(cache,mmap_mode='r')[ix],np.float32);assert x.shape==(len(w),6,width) and np.isfinite(x).all();n=np.linalg.norm(x,axis=-1,keepdims=True);assert (n>0).all();return x/n
def orders(seed,n):
 g=torch.Generator().manual_seed(seed);return [torch.randperm(n,generator=g).numpy().astype(np.int32) for _ in range(40)]
def same_preprocessing(left,right):
 assert set(left)==set(right)
 for k in left:
  if k in ('median','mean','std'):assert np.array_equal(np.asarray(left[k]),np.asarray(right[k])),k
  else:assert left[k]==right[k],k
def predict(state,v,g,s,enabled):
 m=ShadedClipResidualHead();m.load_state_dict(state,strict=True);m.eval();out=[]
 with torch.inference_mode():
  for start in range(0,len(v),64):
   ix=torch.arange(start,min(start+64,len(v)));out.append(torch.sigmoid(m(v[ix],g[ix],s[ix],enabled)).numpy())
 p=np.concatenate(out).astype(np.float32);assert p.shape==(1521,11) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return p
def gate(out):
 req=('raw_all_four_before_calibration_labels.npz','training_runs_before_calibration.json','raw_complete_before_calibration.json','recipes_binaries_before_screen_labels.npz','calibration_recipes.json','frozen_before_screen_labels.json','predictions.npz','results.json')
 if not all((out/x).is_file() for x in req):raise RuntimeError('producer not terminal')
 r=json.loads((out/'results.json').read_text());assert r['status']=='completed' and r['fits']==4;return r
def main(sp):
 spec=json.loads(sp.read_text());cp=ROOT/spec['producer_config'];c=json.loads(cp.read_text());out=ROOT/c['output'];result=gate(out);assert sha(cp)==spec['producer_config_sha256'] and sha(ROOT/spec['producer_source'])==spec['producer_source_sha256'] and sha(out/'results.json')==spec['producer_results_sha256'];assert result['config_sha256']==sha(cp) and result['input_sha256']==c['input_sha256']
 for p,h in c['input_sha256'].items():assert sha(ROOT/p if not Path(p).is_absolute() else p)==h,p
 parts=json.loads((ROOT/c['manifest']).read_text())['parts'];tr,cal,screen=[list(map(str,parts[k]['ids'])) for k in ('train','calibration','screen')];assert list(map(len,(tr,cal,screen)))==[1553,500,1021] and len(set(tr+cal+screen))==3074;ev=cal+screen
 rawp=out/'raw_all_four_before_calibration_labels.npz';binp=out/'recipes_binaries_before_screen_labels.npz';recipep=out/'calibration_recipes.json';rm=json.loads((out/'raw_complete_before_calibration.json').read_text());fm=json.loads((out/'frozen_before_screen_labels.json').read_text());runs=json.loads((out/'training_runs_before_calibration.json').read_text());assert rm['records']==fm['records']==runs==result['records'];assert rm['rows']==1521 and rm['config_sha256']==sha(cp);assert sha(rawp)==rm['raw_sha256']==fm['raw_sha256']==result['raw_sha256'];assert sha(binp)==fm['binaries_sha256']==result['binaries_sha256'];assert sha(recipep)==fm['recipes_sha256']
 with np.load(rawp,allow_pickle=False) as z:
  assert z['item_id'].astype(str).tolist()==ev;raw={(a,s):z[f'{a}_seed{s}_raw'].copy() for s in SEEDS for a in ARMS}
 with np.load(binp,allow_pickle=False) as z:
  assert z['item_id'].astype(str).tolist()==ev;bins={(a,s):z[f'{a}_seed{s}_binary'].copy() for s in SEEDS for a in ARMS}
 recipes={(x['arm'],x['seed']):x['recipe'] for x in json.loads(recipep.read_text())};assert set(recipes)==set(raw)==set(bins)
 with np.load(out/'predictions.npz',allow_pickle=False) as z:
  assert z['item_id'].astype(str).tolist()==ev
  for a,s in raw:assert np.array_equal(z[f'{a}_seed{s}_raw'],raw[a,s]) and np.array_equal(z[f'{a}_seed{s}_binary'],bins[a,s])
 # Independent cache assembly: normalize each DINO/SigLIP view, concatenate and divide sqrt(2); normalize shaded CLIP views.
 allids=tr+ev;d=cache_rows(ROOT/c['dino_cache'],ROOT/c['dino_ids'],allids,1536);si=cache_rows(ROOT/c['siglip_cache'],ROOT/c['siglip_ids'],allids,2304);v=torch.from_numpy((np.concatenate([d,si],-1)/np.sqrt(2)).astype(np.float32))[1553:];s=torch.from_numpy(cache_rows(ROOT/c['shaded_cache'],ROOT/c['shaded_ids'],allids,2048))[1553:]
 sc=json.loads((ROOT/c['preprocessing']).read_text());assert sc['fit_ids_sha256']==ids_sha256(tr);geo=torch.from_numpy(transform_geometry(cleaned_geometry(assemble(ROOT/c['data_root'],'train')[0]),allids,sc))[1553:]
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);hist=np.load(ROOT/c['historical_predictions'],allow_pickle=False);assert hist['item_id'].astype(str).tolist()==ev;records=[]
 for seed in SEEDS:
  op=out/f'orders_seed{seed}.npz';expected=orders(seed,1553)
  with np.load(op,allow_pickle=False) as z:assert z.files==[f'e{i}' for i in range(40)] and all(np.array_equal(z[f'e{i}'],expected[i]) for i in range(40))
  pair=[x for x in runs if x['seed']==seed];assert len(pair)==2 and pair[0]['initial_sha256']==pair[1]['initial_sha256'] and pair[0]['orders_sha256']==pair[1]['orders_sha256']==sha(op)
  initial=Path(c['models'])/f'initial_seed{seed}.pt';assert sha(initial)==pair[0]['initial_sha256'];init=torch.load(initial,map_location='cpu',weights_only=False)
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(seed);rebuilt=ShadedClipResidualHead().state_dict()
  assert set(rebuilt)==set(init) and all(torch.equal(rebuilt[k],init[k]) for k in init)
  for arm in ARMS:
   rec=next(x for x in pair if x['arm']==arm);ck=torch.load(rec['checkpoint'],map_location='cpu',weights_only=False);assert sha(rec['checkpoint'])==rec['checkpoint_sha256'] and ck['seed']==seed and ck['arm']==arm and ck['epochs']==40 and ck['updates']==rec['updates']==1000 and ck['training_ids']==tr and ck['calibration_ids']==cal and ck['screen_ids']==screen and ck['initial_sha256']==sha(initial) and ck['orders_sha256']==sha(op) and ck['config_sha256']==sha(cp);same_preprocessing(ck['geometry_preprocessing'],sc);assert set(init)==set(ck['model']);p=predict(ck['model'],v,geo,s,arm=='shaded');assert np.array_equal(p,raw[arm,seed]);b=apply_block_calibration_v2(p,p[:,:10],recipes[arm,seed]);assert b.dtype==np.int8 and np.array_equal(b,bins[arm,seed]);assert rec['reload_max_abs']==0.0
   if arm=='zero':assert np.array_equal(p,hist[f'zero_seed{seed}_raw']) and np.array_equal(b,hist[f'zero_seed{seed}_binary'])
   records.append({'training_seed':seed,'arm':arm,'all1521_raw_exact':True,'all1521_binary_exact':True})
 hist.close()
 # Targets only after all four CPU replays and staged SHA/binary checks.
 t=pd.read_csv(ROOT/c['labels'],dtype={'item_id':str}).set_index('item_id');yc0=t.loc[cal,TARGET_COLUMNS].to_numpy();y0=t.loc[screen,TARGET_COLUMNS].to_numpy();assert np.isin(yc0,(0,1)).all() and np.isin(y0,(0,1)).all();yc=yc0.astype(np.int8);y=y0.astype(np.int8);metrics={};comparisons=[]
 for seed in SEEDS:
  for arm in ARMS:
   recipe=fit_block_calibration_v2(yc,raw[arm,seed][:500],raw[arm,seed][:500,:10]);assert recipe==recipes[arm,seed];b=apply_block_calibration_v2(raw[arm,seed],raw[arm,seed][:,:10],recipe);score,f,tp,fp,fn=manual(y,b[500:]);stored=result['metrics'][f'{arm}_seed{seed}'];assert all(abs(score[k]-stored['score'][k])<=1e-12 for k in score);assert np.array_equal(f,stored['f1']) and np.array_equal(tp,stored['tp']) and np.array_equal(fp,stored['fp']) and np.array_equal(fn,stored['fn']);q=recipe['quality'];recon=enforce_quality_consistency(raw[arm,seed][500:],q['alpha'],q['rule']);assert np.array_equal(average_precision_score(y,raw[arm,seed][500:],average=None),stored['raw_ap']) and np.array_equal(average_precision_score(y,recon,average=None),stored['reconciled_ap']);metrics[arm,seed]=score
  prod=next(x for x in result['comparisons'] if x['seed']==seed);shaded,zero=metrics['shaded',seed],metrics['zero',seed];delta=shaded['score']-zero['score'];assert abs(delta-prod['score_delta'])<=1e-12;assert abs((shaded['quality_f1']-zero['quality_f1'])-prod['quality_f1_delta'])<=1e-12;assert abs((shaded['artefacts_f1']-zero['artefacts_f1'])-prod['artefacts_f1_delta'])<=1e-12;comparisons.append({'training_seed':seed,'score_delta':delta,'quality_f1_delta':shaded['quality_f1']-zero['quality_f1'],'artefacts_f1_delta':shaded['artefacts_f1']-zero['artefacts_f1'],'paired_bootstrap':bootstrap(y,bins['zero',seed][500:],bins['shaded',seed][500:],spec['bootstrap_replicates'],spec['bootstrap_seed']+seed)})
 (sp.parent/'results.json').write_text(json.dumps({'status':'passed','records':records,'comparisons':comparisons,'limitations':'Reused development screen; fixed-arm evidence only, no promotion claim.'},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);main(p.parse_args().config)
