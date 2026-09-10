"""Independent CPU audit of frozen shaded residual checkpoints on canonical remaining5890."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from src.block_calibration_v2 import apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import enforce_quality_consistency
from src.nested_seven_contract import ids_sha256
from src.shaded_clip_residual_head import ShadedClipResidualHead
from src.tabular_pipeline import assemble,cleaned_geometry
SEEDS=(42,43);ARMS=('zero','shaded')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manual(y,b):
 assert y.shape==b.shape==(5890,11) and b.dtype==np.int8 and np.isin(y,(0,1)).all() and np.isin(b,(0,1)).all();yb=y.astype(bool);bb=b.astype(bool);tp=(yb&bb).sum(0);fp=((~yb)&bb).sum(0);fn=(yb&(~bb)).sum(0);d=2*tp+fp+fn;f=np.divide(2*tp,d,out=np.zeros(11),where=d>0);s=y[:,:10].sum(0);a=float(f[:10]@s/s.sum());return {'quality_f1':float(f[10]),'artefacts_f1':a,'score':float(10*(f[10]+a))},f,tp,fp,fn
def bootstrap(y,a,b,n,seed):
 r=np.random.default_rng(seed);x=[]
 for _ in range(n):
  q=r.integers(0,len(y),len(y));x.append(manual(y[q],b[q])[0]['score']-manual(y[q],a[q])[0]['score'])
 return {'replicates':n,'bootstrap_seed':seed,'mean':float(np.mean(x)),'ci95':np.quantile(x,[.025,.975]).tolist(),'conditional_fixed_predictions':True}
def rows(cache,idp,w,width):
 ids=pd.read_csv(idp,dtype={'item_id':str}).item_id.tolist();assert len(ids)==len(set(ids));ix=pd.Index(ids).get_indexer(w);assert (ix>=0).all();x=np.asarray(np.load(cache,mmap_mode='r')[ix],np.float32);assert x.shape==(len(w),6,width) and np.isfinite(x).all();n=np.linalg.norm(x,axis=-1,keepdims=True);assert (n>0).all();return x/n
def same_preprocessing(a,b):
 assert set(a)==set(b)
 for k in a:
  if k in ('median','mean','std'):assert np.array_equal(np.asarray(a[k]),np.asarray(b[k])),k
  else:assert a[k]==b[k],k
def predict(state,v,g,s,enabled):
 m=ShadedClipResidualHead();m.load_state_dict(state,strict=True);m.eval();out=[]
 with torch.inference_mode():
  for start in range(0,len(v),64):
   ix=torch.arange(start,min(start+64,len(v)));out.append(torch.sigmoid(m(v[ix],g[ix],s[ix],enabled)).numpy())
 p=np.concatenate(out).astype(np.float32);assert p.shape==(5954,11) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return p
def gate(out):
 req=('raw_all_four_before_labels.npz','binaries_all_four_before_labels.npz','frozen_records_before_labels.json','prediction_complete_before_labels.json','predictions.npz','results.json')
 if not all((out/x).is_file() for x in req):raise RuntimeError('producer not terminal')
 r=json.loads((out/'results.json').read_text());assert r['status']=='completed' and r['rows']==5890;return r
def main(sp):
 spec=json.loads(sp.read_text());assert isinstance(spec['producer_results_sha256'],str);cp=ROOT/spec['producer_config'];c=json.loads(cp.read_text());out=ROOT/c['output'];result=gate(out);assert sha(cp)==spec['producer_config_sha256'] and sha(ROOT/spec['producer_source'])==spec['producer_source_sha256'] and sha(out/'results.json')==spec['producer_results_sha256'];assert result['config_sha256']==sha(cp)
 for p,h in c['input_sha256'].items():assert sha(ROOT/p if not Path(p).is_absolute() else p)==h,p
 assert sha(ROOT/spec['source_training_config'])==spec['source_training_config_sha256']
 source_result_path=ROOT/spec['source_training_results'];assert sha(source_result_path)==spec['source_training_results_sha256'];source_result=json.loads(source_result_path.read_text());assert source_result['status']=='completed'
 parts=json.loads((ROOT/c['manifest']).read_text())['parts'];tr,cal,screen=[list(map(str,parts[k]['ids'])) for k in ('train','calibration','screen')];known=tr+cal+screen;allids=pd.read_csv(ROOT/c['labels'],dtype={'item_id':str}).item_id.tolist();ext=[x for x in allids if x not in set(known)];rep=cal[:64];use=rep+ext;assert list(map(len,(tr,cal,screen,ext,use)))==[1553,500,1021,5890,5954] and len(set(allids))==8964 and not set(known)&set(ext) and set(known)|set(ext)==set(allids)
 manifest=json.loads((out/'prediction_complete_before_labels.json').read_text());records=json.loads((out/'frozen_records_before_labels.json').read_text());assert manifest['records']==records==result['records'] and manifest['rows']==5890 and manifest['ids_sha256']==ids_sha256(ext) and manifest['config_sha256']==sha(cp) and manifest['source_recipes_sha256']==sha(ROOT/c['source_recipes']);rawp=out/'raw_all_four_before_labels.npz';binp=out/'binaries_all_four_before_labels.npz';assert sha(rawp)==manifest['raw_sha256']==result['raw_sha256'] and sha(binp)==manifest['binaries_sha256']==result['binaries_sha256']
 with np.load(rawp,allow_pickle=False) as z:assert z['item_id'].astype(str).tolist()==ext;raw={(a,s):z[f'{a}_seed{s}_raw'].copy() for s in SEEDS for a in ARMS}
 with np.load(binp,allow_pickle=False) as z:assert z['item_id'].astype(str).tolist()==ext;bins={(a,s):z[f'{a}_seed{s}_binary'].copy() for s in SEEDS for a in ARMS}
 with np.load(out/'predictions.npz',allow_pickle=False) as z:
  assert z['item_id'].astype(str).tolist()==ext
  for k in raw:
   a,s=k;assert np.array_equal(z[f'{a}_seed{s}_raw'],raw[k]) and np.array_equal(z[f'{a}_seed{s}_binary'],bins[k])
 recipes={(x['arm'],x['seed']):x['recipe'] for x in json.loads((ROOT/c['source_recipes']).read_text())};assert set(recipes)==set(raw)
 with np.load(ROOT/c['source_predictions'],allow_pickle=False) as z:
  assert z['item_id'].astype(str).tolist()==cal+screen;knownraw={(a,s):z[f'{a}_seed{s}_raw'][:64].copy() for s in SEEDS for a in ARMS};knownbin={(a,s):z[f'{a}_seed{s}_binary'][:64].copy() for s in SEEDS for a in ARMS}
 d=rows(ROOT/c['dino_cache'],ROOT/c['dino_ids'],use,1536);si=rows(ROOT/c['siglip_cache'],ROOT/c['siglip_ids'],use,2304);v=torch.from_numpy((np.concatenate([d,si],-1)/np.sqrt(2)).astype(np.float32));shade=torch.from_numpy(rows(ROOT/c['shaded_cache'],ROOT/c['shaded_ids'],use,2048));sc=json.loads((ROOT/c['preprocessing']).read_text());assert sc['fit_ids_sha256']==ids_sha256(tr);geo=torch.from_numpy(transform_geometry(cleaned_geometry(assemble(ROOT/c['data_root'],'train')[0]),use,sc));torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);audit=[]
 for seed in SEEDS:
  for arm in ARMS:
   rec=next(x for x in records if x['seed']==seed and x['arm']==arm);source_rec=next(x for x in source_result['records'] if x['seed']==seed and x['arm']==arm);assert rec['checkpoint_sha256']==source_rec['checkpoint_sha256'];source_out=(ROOT/c['source_predictions']).parent;assert sha(source_out/f'orders_seed{seed}.npz')==source_rec['orders_sha256'];assert sha(Path(c['models'])/f'initial_seed{seed}.pt')==source_rec['initial_sha256'];ckp=Path(c['models'])/f'{arm}_seed{seed}.pt';assert sha(ckp)==rec['checkpoint_sha256'];ck=torch.load(ckp,map_location='cpu',weights_only=False);assert ck['orders_sha256']==source_rec['orders_sha256'] and ck['initial_sha256']==source_rec['initial_sha256'] and ck['seed']==seed and ck['arm']==arm and ck['training_ids']==tr and ck['calibration_ids']==cal and ck['screen_ids']==screen and ck['updates']==1000 and ck['epochs']==40 and ck['config_sha256']==c['source_config_sha256'];same_preprocessing(ck['geometry_preprocessing'],sc);p=predict(ck['model'],v,geo,shade,arm=='shaded');b=apply_block_calibration_v2(p,p[:,:10],recipes[arm,seed]);assert b.dtype==np.int8 and np.array_equal(p[:64],knownraw[arm,seed]) and np.array_equal(b[:64],knownbin[arm,seed]) and np.array_equal(p[64:],raw[arm,seed]) and np.array_equal(b[64:],bins[arm,seed]);assert rec['known64_exact'] is True and rec['reload_max_abs']==0.;audit.append({'training_seed':seed,'arm':arm,'known64_exact':True,'all5890_raw_exact':True,'all5890_binary_exact':True})
 # Target labels enter only after every independent replay and staged SHA check.
 t=pd.read_csv(ROOT/c['labels'],dtype={'item_id':str}).set_index('item_id');y0=t.loc[ext,TARGET_COLUMNS].to_numpy();assert np.isin(y0,(0,1)).all();y=y0.astype(np.int8);scores={};comparisons=[]
 for seed in SEEDS:
  for arm in ARMS:
   score,f,tp,fp,fn=manual(y,bins[arm,seed]);stored=result['metrics'][f'{arm}_seed{seed}'];assert all(abs(score[k]-stored['score'][k])<=1e-12 for k in score);assert np.array_equal(f,stored['f1']) and np.array_equal(tp,stored['tp']) and np.array_equal(fp,stored['fp']) and np.array_equal(fn,stored['fn']);q=recipes[arm,seed]['quality'];recon=enforce_quality_consistency(raw[arm,seed],q['alpha'],q['rule']);assert np.array_equal(average_precision_score(y,raw[arm,seed],average=None),stored['raw_ap']) and np.array_equal(average_precision_score(y,recon,average=None),stored['reconciled_ap']);scores[arm,seed]=score
  prod=next(x for x in result['comparisons'] if x['seed']==seed);shaded,zero=scores['shaded',seed],scores['zero',seed];delta=shaded['score']-zero['score'];quality_delta=shaded['quality_f1']-zero['quality_f1'];defect_delta=shaded['artefacts_f1']-zero['artefacts_f1'];assert abs(delta-prod['score_delta'])<=1e-12 and abs(quality_delta-prod['quality_f1_delta'])<=1e-12 and abs(defect_delta-prod['artefacts_f1_delta'])<=1e-12;comparisons.append({'training_seed':seed,'score_delta':delta,'quality_f1_delta':quality_delta,'artefacts_f1_delta':defect_delta,'paired_bootstrap':bootstrap(y,bins['zero',seed],bins['shaded',seed],spec['bootstrap_replicates'],spec['bootstrap_seed']+seed)})
 (sp.parent/'results.json').write_text(json.dumps({'status':'passed','records':audit,'comparisons':comparisons,'limitations':'Reused development5890; frozen fixed-arm evidence only.'},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);main(p.parse_args().config)
