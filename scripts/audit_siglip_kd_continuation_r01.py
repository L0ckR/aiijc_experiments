"""Independent completion audit for the matched SigLIP KD continuation."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.nested_seven_gpu_producer_v2 import load_external
from scripts.probe_siglip_kd_continuation_r01 import descriptor
from scripts.train_v2 import loader,seed_everything
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.data_v2 import MultiViewDatasetStrict
from src.dino_stat_net_v2 import DinoStatNetV2
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.metrics import enforce_quality_consistency
from src.nested_seven_contract import ids_sha256,validate_plan
from src.precision_contract import apply_precision_contract,training_precision_contract
from src.tabular_pipeline import assemble,cleaned_geometry
SEEDS=(42,43);ARMS=('head','last4')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manual(y,b):
 assert b.dtype==np.int8 and np.isin(y,(0,1)).all() and np.isin(b,(0,1)).all();y=y.astype(bool);b=b.astype(bool);tp=(y&b).sum(0);fp=((~y)&b).sum(0);fn=(y&(~b)).sum(0);d=2*tp+fp+fn;f=np.divide(2*tp,d,out=np.zeros(11),where=d>0);support=y[:,:10].sum(0);s={'quality_f1':float(f[10]),'artefacts_f1':float(f[:10]@support/support.sum())};s['score']=10*(s['quality_f1']+s['artefacts_f1']);return s,f,tp,fp,fn
def bootstrap(y,a,b,n,seed):
 r=np.random.default_rng(seed);v=[]
 for _ in range(n):
  q=r.integers(0,len(y),len(y));v.append(manual(y[q],b[q])[0]['score']-manual(y[q],a[q])[0]['score'])
 return {'replicates':n,'bootstrap_seed':seed,'mean':float(np.mean(v)),'ci95':np.quantile(v,[.025,.975]).tolist(),'conditional_fixed_predictions':True}
def same_preprocessing(a,b):
 assert set(a)==set(b)
 for k in a:
  if k in ('median','mean','std'):assert np.array_equal(np.asarray(a[k]),np.asarray(b[k])),k
  else:assert a[k]==b[k],k
def gate(out):
 req=('image_hashes_before_training.json','cache_before_training.json','cached_live_update_parity_before_training.json','training_runs_before_calibration.json','all_raw_before_calibration.npz','raw_complete_before_calibration.json','recipes.json','binaries_before_held.npz','recipes_complete_before_held.json','results.json')
 if not all((out/x).is_file() for x in req):raise RuntimeError('producer not terminal')
 r=json.loads((out/'results.json').read_text());assert r['status']=='completed' and r['fits']==4;return r
def model(cfg,ck,arm):
 if arm=='head':m=FrozenViewHeadV2(2304,766,width=256).cuda()
 else:
  m=DinoStatNetV2(766,384,False,4,backbone=cfg['backbone']['backbone']);load_external(m.backbone,cfg['backbone']);m.backbone.set_grad_checkpointing(True);m=m.cuda()
 m.load_state_dict(ck['model'],strict=True);return m.eval()
@torch.inference_mode()
def predict_head(m,v,g):
 return np.concatenate([m(v[i:i+1],g[i:i+1]).sigmoid().cpu().numpy() for i in range(len(v))])
@torch.inference_mode()
def predict_live(m,ds,index,expected):
 out=[];seen=[]
 for batch in loader(torch.utils.data.Subset(ds,index),1,2):out.append(m(batch['images'].cuda(non_blocking=True),batch['geometry'].cuda(non_blocking=True)).sigmoid().cpu().numpy());seen+=batch['item_id']
 assert seen==expected;return np.concatenate(out)
def main(specpath):
 spec=json.loads(specpath.read_text());cp=ROOT/spec['producer_config'];cfg=json.loads(cp.read_text());out=ROOT/cfg['output'];res=gate(out);assert sha(ROOT/spec['producer_source'])==spec['producer_source_sha256'] and sha(cp)==spec['producer_config_sha256'] and spec['producer_results_sha256'] and sha(out/'results.json')==spec['producer_results_sha256']
 assert res['config_sha256']==sha(cp) and res['source_sha256']==spec['producer_source_sha256'] and res['input_sha256']==cfg['input_sha256'] and res['columns']==list(TARGET_COLUMNS);assert set(spec['checkpoint_sha256'])=={f'o0_{a}_seed{s}' for s in SEEDS for a in ARMS}
 for p,h in cfg['input_sha256'].items():assert sha(p)==h,p
 torch.set_num_threads(2);torch.set_num_interop_threads(1);seed_everything(42);apply_precision_contract(training_precision_contract())
 plan=json.loads((ROOT/cfg['splits']).read_text());validate_plan(plan);outer=plan['outer_splits'][0];dev,cal,held=[outer[k] for k in ('dev_ids','cal_ids','held_ids')];assert list(map(len,(dev,cal,held)))==[3976,1985,3003] and len(set(dev+cal+held))==8964;ids=dev+cal+held
 parents={s:torch.load(cfg['parents'][str(s)],map_location='cpu',weights_only=False) for s in SEEDS};teacher_sha=sha(cfg['teacher'])
 for s,p in parents.items():assert p['outer']==0 and p['seed']==s and p['arm']=='stack7_kd' and p['epochs']==40 and p['training_ids']==dev and p['calibration_ids']==cal and p['held_ids']==held and p['training_ids_sha256']==ids_sha256(dev) and p['calibration_ids_sha256']==ids_sha256(cal) and p['held_ids_sha256']==ids_sha256(held) and p['teacher_inputs_sha256']==teacher_sha
 same_preprocessing(parents[42]['geometry_preprocessing'],parents[43]['geometry_preprocessing']);pre=parents[42]['geometry_preprocessing'];g=transform_geometry(cleaned_geometry(assemble(ROOT/cfg['data_root'],'train')[0]),ids,pre);assert g.shape==(8964,766) and np.isfinite(g).all();gt=torch.from_numpy(g).cuda()
 gf=pd.DataFrame(g,columns=pre['columns']);gf.insert(0,'item_id',ids);images={x:ROOT/cfg['image_root']/(x+'.png') for x in ids};saved_images=json.loads((out/'image_hashes_before_training.json').read_text());assert saved_images==json.loads((ROOT/cfg['image_hash_manifest']).read_text()) and all(sha(images[x])==saved_images[x] for x in ids)
 ds=MultiViewDatasetStrict(pd.DataFrame({'item_id':ids}),images,gf,384,False,'none');ds.transform=cache_transform(json.loads((ROOT/cfg['cache_config']).read_text()))
 livepath=Path(cfg['models'])/'initial_live_descriptors.npy';live=np.load(livepath,mmap_mode='r');cache_record=json.loads((out/'cache_before_training.json').read_text());assert live.shape==(8964,6,2304) and live.dtype==np.float16 and sha(livepath)==cache_record['sha256'] and np.load(Path(cfg['models'])/'initial_live_descriptor_ids.npy').astype(str).tolist()==ids;cacheids=pd.read_csv(ROOT/cfg['cache_ids'],dtype={'item_id':str}).item_id.tolist();hist=np.asarray(np.load(ROOT/cfg['cache'],mmap_mode='r')[pd.Index(cacheids).get_indexer(ids)],np.float32);assert cache_record['descriptor_max_abs_vs_historical']==float(np.abs(live.astype(np.float32)-hist).max());del hist;v=torch.from_numpy(np.array(live,np.float32)).cuda()
 parity=json.loads((out/'cached_live_update_parity_before_training.json').read_text());assert parity==res['cached_live_update_parity'] and [x['seed'] for x in parity]==list(SEEDS) and all(x['rows']==8 and x['scope']=='discarded own-dev update' and max(x['loss_max_abs'],x['gradient_max_abs'],x['state_max_abs'])<=x['tolerance']==1e-6 for x in parity)
 with np.load(cfg['teacher'],allow_pickle=False) as z:assert z['o0_item_id'].astype(str).tolist()==dev;t=z['o0_teacher_target_t2'];assert t.shape==(3976,11) and np.isfinite(t).all()
 runs=json.loads((out/'training_runs_before_calibration.json').read_text());assert runs==res['training_runs'] and len(runs)==4;rawstage=json.loads((out/'raw_complete_before_calibration.json').read_text());rawp=out/'all_raw_before_calibration.npz';recipep=out/'recipes.json';binp=out/'binaries_before_held.npz';assert rawstage=={'rows':4988,'runs':4,'raw_sha256':sha(rawp),'config_sha256':sha(cp)};stage=json.loads((out/'recipes_complete_before_held.json').read_text());relative=Path(cfg['output']);expected_stage={str(relative/p.name):sha(p) for p in (rawp,recipep,binp)};assert stage==expected_stage==res['stage_sha256'];recipes=json.loads(recipep.read_text());raw={};bins={}
 with np.load(rawp,allow_pickle=False) as rz,np.load(binp,allow_pickle=False) as bz:
  assert rz['item_id'].astype(str).tolist()==bz['item_id'].astype(str).tolist()==cal+held
  for s in SEEDS:
   orderp=out/f'seed{s}_orders.npz';expected=__import__('scripts.train_nested_stack7_distill_r01',fromlist=['fixed_orders']).fixed_orders(s,len(dev),3)
   with np.load(orderp,allow_pickle=False) as oz:assert all(np.array_equal(oz[f'epoch{i+1}'],expected[i]) for i in range(3))
   for arm in ARMS:
    key=f'o0_{arm}_seed{s}';rec=next(x for x in runs if x['seed']==s and x['arm']==arm);ckp=Path(rec['checkpoint']);assert sha(ckp)==rec['checkpoint_sha256']==spec['checkpoint_sha256'][key];ck=torch.load(ckp,map_location='cpu',weights_only=False);assert ck['outer']==0 and ck['seed']==s and ck['arm']==arm and ck['epochs']==3 and ck['training_ids']==dev and ck['calibration_ids']==cal and ck['held_ids']==held and ck['parent_sha256']==sha(cfg['parents'][str(s)]) and ck['teacher_sha256']==teacher_sha and ck['orders_sha256']==sha(orderp) and ck['config_sha256']==sha(cp) and ck['updates']==rec['updates'] and rec['updates']=={'successful':1491,'skipped':0};same_preprocessing(ck['geometry_preprocessing'],pre);m=model(cfg,ck,arm);p=predict_head(m,v[len(dev):],gt[len(dev):]) if arm=='head' else predict_live(m,ds,list(range(len(dev),len(ids))),cal+held);endpoint=out/(key+'_raw.npz')
    with np.load(endpoint,allow_pickle=False) as ez:assert ez['item_id'].astype(str).tolist()==cal+held and ez['reload_probe_raw'].shape==(16,11) and np.array_equal(ez['raw'],p)
    assert p.shape==(4988,11) and np.isfinite(p).all() and np.array_equal(p,rz[key+'_raw']);b=apply_block_calibration_v2(p,p[:,:10],recipes[key]);assert b.dtype==np.int8 and np.array_equal(b,bz[key+'_binary']);raw[key]=p;bins[key]=b;del m;torch.cuda.empty_cache()
 # Labels only after all four full checkpoint replays and binary checks.
 frame=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str}).set_index('item_id');yc0=frame.loc[cal,TARGET_COLUMNS].to_numpy();yh0=frame.loc[held,TARGET_COLUMNS].to_numpy();assert np.isin(yc0,(0,1)).all() and np.isin(yh0,(0,1)).all();yc,yh=yc0.astype(np.int8),yh0.astype(np.int8);comparisons=[]
 for s in SEEDS:
  score={}
  for arm in ARMS:
   key=f'o0_{arm}_seed{s}';recipe=fit_block_calibration_v2(yc,raw[key][:len(cal)],raw[key][:len(cal),:10]);assert recipe==recipes[key];p=raw[key][len(cal):];b=bins[key][len(cal):];q=recipe['quality'];re=enforce_quality_consistency(p,q['alpha'],q['rule']);sm,f,tp,fp,fn=manual(yh,b);stored=res['per_seed'][str(s)][arm];assert all(abs(sm[k]-stored['score'][k])<=1e-12 for k in sm) and np.array_equal(f,stored['f1']) and np.array_equal(tp,stored['tp']) and np.array_equal(fp,stored['fp']) and np.array_equal(fn,stored['fn']) and np.array_equal(average_precision_score(yh,p,average=None),stored['raw_ap']) and np.array_equal(average_precision_score(yh,re,average=None),stored['reconciled_ap']);score[arm]=sm
  prod=next(x for x in res['comparisons'] if x['seed']==s);delta=score['last4']['score']-score['head']['score'];assert abs(delta-prod['score_delta'])<=1e-12 and abs(10*(score['last4']['quality_f1']-score['head']['quality_f1'])-prod['quality_points_delta'])<=1e-12 and abs(10*(score['last4']['artefacts_f1']-score['head']['artefacts_f1'])-prod['defect_points_delta'])<=1e-12;comparisons.append({'training_seed':s,'score_delta':delta,'paired_bootstrap':bootstrap(yh,bins[f'o0_head_seed{s}'][len(cal):],bins[f'o0_last4_seed{s}'][len(cal):],spec['bootstrap_replicates'],spec['bootstrap_seed']+s)})
 (specpath.parent/'results.json').write_text(json.dumps({'status':'passed','all_four_full_raw_exact':True,'all_four_binary_exact':True,'comparisons':comparisons,'limitations':['Reused outer0 held; conditional fixed-prediction intervals.']},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);main(p.parse_args().config)
