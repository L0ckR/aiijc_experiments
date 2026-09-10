"""Independent terminal-only audit for the large DINO depth screen."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.config import TARGET_COLUMNS
from src.data_v2 import MultiViewDatasetStrict
from src.precision_contract import training_precision_contract,apply_precision_contract
from src.tabular_pipeline import assemble,cleaned_geometry
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from scripts.train_v2 import loader,infer,seed_everything
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.train_dino_dense_depth_screen import make_model
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from scripts.train_dino_dense_depth_large import split_ids
from scripts.refit_seven_gpu_producer import fit_geometry_frame
from src.nested_seven_contract import ids_sha256
import gc

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manual(y,b):
 y=np.asarray(y,bool);b=np.asarray(b,bool);tp=(y&b).sum(0);fp=((~y)&b).sum(0);fn=(y&~b).sum(0);den=2*tp+fp+fn;f=np.divide(2*tp,den,out=np.zeros(11,float),where=den>0);sup=y[:,:10].sum(0);af=float(np.dot(f[:10],sup)/sup.sum());return {'quality_f1':float(f[-1]),'artefacts_f1':af,'score':float(10*f[-1]+10*af)},f,tp,fp,fn
def boot(y,ref,cand,n,seed):
 rng=np.random.default_rng(seed);d=[]
 for _ in range(n):
  ix=rng.integers(0,len(y),len(y));d.append(manual(y[ix],cand[ix])[0]['score']-manual(y[ix],ref[ix])[0]['score'])
 return {'n':n,'seed':seed,'mean':float(np.mean(d)),'ci95':np.quantile(d,[.025,.975]).tolist(),'conditional_fixed_predictions':True}
def terminal_gate(out):
 required=['raw_complete.json','calibration_complete.json','results.json']
 docs={name:json.loads((out/name).read_text()) for name in required}
 if any(doc.get('status')!='completed' for doc in docs.values()):raise RuntimeError('run is not terminal; held targets remain unopened')
 if docs['raw_complete.json'].get('held_labels_read') is not False or docs['calibration_complete.json'].get('held_labels_read') is not False:raise RuntimeError('label-staging attestation failed')
 if len(docs['raw_complete.json'].get('records',[]))!=4:raise RuntimeError('four raw records required')
 return docs
def main(sp):
 spec=json.loads(sp.read_text());cp=ROOT/spec['run_config'];cfg=json.loads(cp.read_text());out=ROOT/cfg['output']
 # This gate intentionally precedes split_ids/read_fit_labels/any target extraction.
 docs=terminal_gate(out)
 if sha(cp)!=spec['run_config_sha256'] or sha(ROOT/'scripts/train_dino_dense_depth_large.py')!=spec['runner_sha256']:raise AssertionError('source/config pin')
 for p,h in cfg['input_sha256'].items():
  if sha(ROOT/p)!=h:raise AssertionError('input pin '+p)
 primary=docs['results.json'];raw_complete=docs['raw_complete.json'];cal_complete=docs['calibration_complete.json'];tr,cal,held=split_ids(cfg);assert [len(tr),len(cal),len(held)]==[5461,500,3003]
 # Targets are first opened after the terminal gate above.
 tab=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str});assert tab.item_id.is_unique;raw_y=tab.set_index('item_id').loc[cal+held,TARGET_COLUMNS].to_numpy();assert np.isin(raw_y,[0,1]).all();yc,yh=raw_y[:500].astype(np.int8),raw_y[500:].astype(np.int8)
 sc=json.loads((out/'preprocessing.json').read_text());assert sc['fit_ids_sha256']==ids_sha256(tr)
 frame=cleaned_geometry(assemble(ROOT/'data/AIC_data','train')[0]);gall,re_sc=fit_geometry_frame(frame.loc[:,json.loads((ROOT/cfg['geometry_schema']).read_text())['columns']],tr,cal+held,'all_cleaned_fit_only')
 assert re_sc['columns']==sc['columns'] and re_sc['dropped']==sc['dropped'] and re_sc['kind']==sc['kind'] and re_sc['fit_ids_sha256']==sc['fit_ids_sha256']
 for key in ('median','mean','std'):assert np.array_equal(np.asarray(re_sc[key]),np.asarray(sc[key])),key
 g=gall[len(tr):];geo=pd.DataFrame(g,columns=sc['columns']);geo.insert(0,'item_id',cal+held)
 ih=json.loads((out/'image_hashes.json').read_text());assert set(ih)==set(tr+cal+held);image_index={i:ROOT/cfg['image_root']/(i+'.png') for i in cal+held};assert all(sha(p)==ih[i] for i,p in image_index.items())
 ds=MultiViewDatasetStrict(pd.DataFrame({'item_id':cal+held}),image_index,geo,336,False,'none');ds.transform=cache_transform(json.loads((ROOT/cfg['cache_config']).read_text()));torch.set_num_threads(2);seed_everything(42);apply_precision_contract(training_precision_contract())
 records=[];bins={};raws={}
 for seed in (42,43):
  order_ref=None;warm=None
  for depth in (4,12):
   arm=f'depth{depth}_seed{seed}';rec=next(x for x in primary['records'] if x['arm']==arm);raw_rec=next(x for x in raw_complete['records'] if x['arm']==arm);assert raw_rec=={k:v for k,v in rec.items() if k not in ('calibration','reload_binary_exact','held')};ckp=Path(rec['checkpoint']);ck=torch.load(ckp,map_location='cpu',weights_only=False)
   assert sha(ckp)==rec['checkpoint_sha256'];assert ck['training_ids']==tr and ck['depth']==depth and ck['seed']==seed and ck['epochs']==3;assert ck['precision_contract']==training_precision_contract()==primary['precision_contract'];csc=ck['preprocessing'];assert csc['columns']==sc['columns'] and csc['dropped']==sc['dropped'] and csc['kind']==sc['kind'] and csc['fit_ids_sha256']==sc['fit_ids_sha256'];assert all(np.array_equal(np.asarray(csc[k]),np.asarray(sc[k])) for k in ('median','mean','std'));assert ck['config_sha256']==sha(cp) and ck['pretrained_sha256']==cfg['recipe']['pretrained_sha256'] and ck['input_sha256']==cfg['input_sha256'];assert ck['updates']=={'successful':2049,'skipped':0};assert rec['updates']==ck['updates'] and rec['first_update']==ck['first_update'];gn=list(ck['first_update']['block_gradient_norms'].values());assert set(ck['first_update']['block_gradient_norms'])==set(map(str,range(12-depth,12))) and gn and all(np.isfinite(gn)) and all(x>0 for x in gn) and np.isfinite(ck['first_update']['parameter_max_update']) and ck['first_update']['parameter_max_update']>0
   orders=json.loads((out/(arm+'_orders.json')).read_text());assert len(orders)==3 and all(len(x)==5461 and len(set(x))==5461 and set(x)==set(tr) for x in orders)
   warm_path=Path(cfg['models'])/f'warm_{seed}.pt';assert sha(warm_path)==ck['warm_sha256']==rec['warm_sha256']
   if order_ref is None:order_ref=orders;warm=ck['warm_sha256']
   else:assert orders==order_ref and ck['warm_sha256']==warm
   with np.load(out/(arm+'_predictions.npz'),allow_pickle=False) as z:
    ids=z['item_id'].astype(str).tolist();p=z['probability'];saved_b=z['prediction'];saved_rp=z['replay_probability']
   with np.load(out/(arm+'_raw.npz'),allow_pickle=False) as rz:
    assert np.array_equal(rz['item_id'].astype(str),np.asarray(ids));assert np.array_equal(rz['probability'],p) and np.array_equal(rz['replay_probability'],saved_rp)
   assert sha(out/(arm+'_raw.npz'))==raw_complete['raw_sha256'][arm];assert ids==cal+held and p.shape==(3503,11) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all();assert saved_rp.shape==p.shape and np.isfinite(saved_rp).all() and (saved_rp>=0).all() and (saved_rp<=1).all();assert float(np.max(np.abs(p-saved_rp)))==rec['reload_max_abs']<=spec['raw_replay_tolerance'];assert rec['reload_binary_exact'] is True
   model=make_model(cfg,depth);missing,unexpected=model.load_state_dict(ck['state'],strict=False);assert not unexpected and set(ck['state'])=={k for k,v in model.named_parameters() if v.requires_grad};rp=infer(model,loader(ds,2,cfg['workers']),torch.device('cuda'));assert rp.shape==(3503,11) and np.isfinite(rp).all() and (rp>=0).all() and (rp<=1).all();err=float(np.max(np.abs(p-rp)));assert err<=spec['raw_replay_tolerance']
   recipe=json.loads((out/(arm+'_calibration.json')).read_text());assert recipe==rec['calibration']==cal_complete['recipes'][arm];assert recipe==fit_block_calibration_v2(yc,p[:500],p[:500,:10]);b=apply_block_calibration_v2(p,p[:,:10],recipe);rb=apply_block_calibration_v2(rp,rp[:,:10],recipe);assert np.array_equal(b,saved_b) and np.array_equal(b,rb)
   score,f,tp,fp,fn=manual(yh,b[500:]);held_rec=rec['held'];assert all(abs(score[k]-held_rec['score'][k])<=1e-12 for k in score);assert np.allclose(f,np.asarray(held_rec['label_f1']),rtol=0,atol=1e-15);assert np.array_equal(np.asarray(held_rec['raw_ap']),average_precision_score(yh,p[500:],average=None));bins[(seed,depth)]=b[500:];raws[(seed,depth)]=p[500:];records.append({'arm':arm,'checkpoint_sha256':sha(ckp),'independent_gpu_replay_max_abs':err,'producer_replay_max_abs':rec['reload_max_abs'],'manual_score':score,'tp':tp.tolist(),'fp':fp.tolist(),'fn':fn.tolist(),'exact_binary':True});del model,ck,rp;gc.collect();torch.cuda.empty_cache()
 result={'status':'passed','records':records,'comparisons':{}}
 for seed in (42,43):
  b4,b12=bins[(seed,4)],bins[(seed,12)];splice=b4.copy();splice[:,:10]=b12[:,:10];assert np.array_equal(splice[:,-1],b4[:,-1]);stored=next(x for x in json.loads((out/'fixed_contrasts.json').read_text())['records'] if x['seed']==seed);assert all(abs(manual(yh,z)[0][k]-stored[name][k])<=1e-12 for z,name in ((b4,'last4'),(b12,'all12'),(splice,'all10_defects_only')) for k in ('quality_f1','artefacts_f1','score'))
  result['comparisons'][str(seed)]={'full11_delta':manual(yh,b12)[0]['score']-manual(yh,b4)[0]['score'],'defect10_splice_delta':manual(yh,splice)[0]['score']-manual(yh,b4)[0]['score'],'full11_bootstrap':boot(yh,b4,b12,spec['bootstrap_replicates'],spec['bootstrap_seed']+seed),'defect10_bootstrap':boot(yh,b4,splice,spec['bootstrap_replicates'],spec['bootstrap_seed']+100+seed)}
 (sp.parent/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);main(ap.parse_args().config)
