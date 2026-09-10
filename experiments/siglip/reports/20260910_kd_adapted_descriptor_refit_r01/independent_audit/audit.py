"""Independent CPU completion audit for matched adapted-descriptor KD refit."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.metrics import enforce_quality_consistency
from src.nested_seven_contract import ids_sha256,validate_plan
from src.precision_contract import training_precision_contract
from src.tabular_pipeline import FeatureCleaner,assemble,cleaned_geometry
ARMS=('unadapted','adapted');SEEDS=(42,43)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ids(p):return pd.read_csv(p,dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist()
def same_scaler(a,b):
 assert set(a)==set(b)
 for k in a:
  if k in ('median','mean','std'):assert np.array_equal(np.asarray(a[k]),np.asarray(b[k])),k
  else:assert a[k]==b[k],k
def geometry(root,fit,predict):
 allids=fit+predict;frame=cleaned_geometry(assemble(Path(root),'train')[0]).loc[allids];cl=FeatureCleaner().fit(frame.iloc[:len(fit)]);z=cl.transform(frame);med=z.iloc[:len(fit)].median().fillna(0);filled=z.fillna(med).astype(np.float32);mean=filled.iloc[:len(fit)].mean().to_numpy(np.float32);std=filled.iloc[:len(fit)].std(ddof=0).to_numpy(np.float32).clip(1e-6);x=np.clip((filled.to_numpy(np.float32)-mean)/std,-10,10).astype(np.float32);assert x.shape==(len(allids),766) and np.isfinite(x).all();return x,{'columns':list(cl.columns),'median':med.to_numpy(np.float32),'mean':mean,'std':std,'dropped':cl.dropped,'fit_ids_sha256':ids_sha256(fit),'kind':'all_cleaned_fit_only'}
def cache(path,idpath,wanted,canonical):
 src=ids(idpath);assert src==canonical and len(set(src))==8964;x=np.load(path,mmap_mode='r');assert x.shape==(8964,6,2304) and x.dtype==np.float16 and np.isfinite(x).all();ix=pd.Index(src).get_indexer(wanted);assert (ix>=0).all();return np.asarray(x[ix],np.float32)
def predict(state,v,g):
 m=FrozenViewHeadV2(2304,g.shape[1],width=256);m.load_state_dict(state,strict=True);m.eval();out=[]
 with torch.inference_mode():
  for i in range(0,len(v),64):out.append(torch.sigmoid(m(torch.from_numpy(np.array(v[i:i+64],np.float32,copy=True)),torch.from_numpy(np.array(g[i:i+64],np.float32,copy=True)))).numpy())
 p=np.concatenate(out).astype(np.float64);assert p.shape==(len(v),11) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return p
def manual(y,b):
 assert np.isin(y,(0,1)).all() and b.dtype==np.int8 and np.isin(b,(0,1)).all();y=y.astype(bool);q=b.astype(bool);tp=(y&q).sum(0);fp=((~y)&q).sum(0);fn=(y&(~q)).sum(0);den=2*tp+fp+fn;f=np.divide(2*tp,den,out=np.zeros(11),where=den>0);support=y[:,:10].sum(0);d=float(f[:10]@support/support.sum());s={'quality_f1':float(f[10]),'artefacts_f1':d,'score':10*(float(f[10])+d)};return s,f,tp,fp,fn
def bootstrap(y,candidate,base,n,seed):
 rng=np.random.default_rng(seed);v=[]
 for _ in range(n):
  q=rng.choice(len(y),len(y),replace=True);v.append(manual(y[q],candidate[q])[0]['score']-manual(y[q],base[q])[0]['score'])
 return {'bootstrap_reps':n,'bootstrap_seed':seed,'mean':float(np.mean(v)),'ci95':np.quantile(v,[.025,.975]).tolist(),'conditional_fixed_predictions':True}
def stage_keys(cfg_output,runs):
 return [r['checkpoint'] for r in runs]+[str(Path(cfg_output)/n) for n in ('raw_all_four_before_calibration.npz','binaries_before_held.npz','recipes.json')]
def gate(out):
 names=('raw_all_four_before_calibration.npz','raw_complete_before_calibration.json','staging_before_calibration.json','binaries_before_held.npz','recipes.json','recipes_complete_before_held.json','staging_before_held.json','results.json')
 assert all((out/n).is_file() for n in names);r=json.loads((out/'results.json').read_text());assert r['status']=='completed' and r['fits']==4;return r
def main(sp):
 spec_start=sha(sp);audit_start=sha(__file__);spec=json.loads(sp.read_text());assert spec['preparation']['status']=='prepared_unexecuted';cp=ROOT/spec['producer_config'];cfg=json.loads(cp.read_text());out=ROOT/cfg['output'];res=gate(out)
 assert spec['producer_source_sha256'] and sha(ROOT/spec['producer_source'])==spec['producer_source_sha256'];assert spec['producer_config_sha256'] and sha(cp)==spec['producer_config_sha256'];assert spec['producer_results_sha256'] and sha(out/'results.json')==spec['producer_results_sha256'];assert set(spec['checkpoint_sha256'])=={f'o0_{a}_seed{s}' for s in SEEDS for a in ARMS}
 assert res['config_sha256']==sha(cp) and res['source_sha256']==spec['producer_source_sha256'] and res['input_sha256']==cfg['input_sha256']
 for p,h in cfg['input_sha256'].items():assert sha(ROOT/p)==h,p
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 plan=json.loads((ROOT/cfg['splits']).read_text());validate_plan(plan);o=plan['outer_splits'][0];dev,cal,held=[list(map(str,o[k])) for k in ('dev_ids','cal_ids','held_ids')];canonical=ids(ROOT/cfg['labels']);assert canonical==plan['item_ids'] and list(map(len,(dev,cal,held)))==[3976,1985,3003]
 # Independently bind completed adapted caches and prior continuation audit.
 aud=json.loads((ROOT/cfg['gpu_independent_audit_results']).read_text());ac=json.loads((ROOT/cfg['gpu_independent_audit_config']).read_text());cont=json.loads((ROOT/cfg['gpu_continuation_results']).read_text());assert aud['status']=='passed' and aud['all_four_full_raw_exact'] is True and aud['all_four_binary_exact'] is True and ac['producer_results_sha256']==sha(ROOT/cfg['gpu_continuation_results']) and cont['status']=='completed' and cont['config_sha256']==ac['producer_config_sha256'] and cont['source_sha256']==ac['producer_source_sha256']
 assert set(ac['checkpoint_sha256'])=={f'o0_{a}_seed{s}' for s in SEEDS for a in ('head','last4')}
 for seed in SEEDS:
  k=str(seed);comp=ROOT/cfg['adapted_cache_completion'][k]['path'];z=json.loads(comp.read_text());xc=ROOT/cfg['extraction_configs'][k];x=json.loads(xc.read_text());assert sha(comp)==cfg['adapted_cache_completion'][k]['sha256'] and z['status']=='completed' and z['seed']==seed and z['shape']==[8964,6,2304] and z['dtype']=='float16' and z['checkpoint_sha256']==ac['checkpoint_sha256'][f'o0_last4_seed{seed}']==cfg['last4_checkpoint_sha256'][k] and z['config_sha256']==sha(xc) and z['precision_contract']==training_precision_contract() and x['seed']==seed and x['checkpoint_sha256']==z['checkpoint_sha256'] and x['independent_audit_config_sha256']==sha(ROOT/cfg['gpu_independent_audit_config']) and x['independent_audit_results_sha256']==sha(ROOT/cfg['gpu_independent_audit_results']) and sha(ROOT/cfg['adapted_caches'][k])==z['descriptors_sha256'] and sha(ROOT/cfg['adapted_ids'][k])==z['ids_sha256']
 wanted=dev+cal+held;un=cache(ROOT/cfg['original_cache'],ROOT/cfg['original_ids'],wanted,canonical);adapt={s:cache(ROOT/cfg['adapted_caches'][str(s)],ROOT/cfg['adapted_ids'][str(s)],wanted,canonical) for s in SEEDS};g,scale=geometry(ROOT/cfg['data_root'],dev,cal+held)
 rawp=out/'raw_all_four_before_calibration.npz';bp=out/'binaries_before_held.npz';rp=out/'recipes.json';rawstage=json.loads((out/'raw_complete_before_calibration.json').read_text());calstage=json.loads((out/'staging_before_calibration.json').read_text());heldstage=json.loads((out/'staging_before_held.json').read_text());recipes=json.loads(rp.read_text());runs=res['runs'];assert len(runs)==4 and rawstage['runs']==runs and rawstage['raw_sha256']==res['raw_sha256']==sha(rawp) and res['binaries_sha256']==sha(bp) and res['recipes_sha256']==sha(rp)
 checkpoint_map={r['checkpoint']:r['checkpoint_sha256'] for r in runs};keys=stage_keys(cfg['output'],runs);expected_stage={**checkpoint_map,keys[-3]:sha(rawp),keys[-2]:sha(bp),keys[-1]:sha(rp)};assert rawstage['config_sha256']==sha(cp) and calstage=={'checkpoint_sha256':checkpoint_map,'raw_sha256':sha(rawp),'config_sha256':sha(cp)} and json.loads((out/'recipes_complete_before_held.json').read_text())=={'raw_sha256':sha(rawp),'binaries_sha256':sha(bp),'recipes_sha256':sha(rp)} and heldstage=={'raw_sha256':sha(rawp),'binaries_sha256':sha(bp),'recipes_sha256':sha(rp),'config_sha256':sha(cp)} and res['stage_sha256']==expected_stage
 with np.load(ROOT/cfg['old_predictions'],allow_pickle=False) as oz,np.load(rawp,allow_pickle=False) as rz,np.load(bp,allow_pickle=False) as bz:
  assert oz['o0_item_id'].astype(str).tolist()==rz['item_id'].astype(str).tolist()==bz['item_id'].astype(str).tolist()==cal+held;replayed={};binaries={}
  for seed in SEEDS:
   parentp=ROOT/cfg['parents'][str(seed)];parent=torch.load(parentp,map_location='cpu',weights_only=False);oldruns=json.loads((ROOT/cfg['old_runs']).read_text());oldrec=[r for r in oldruns if (r['outer'],r['seed'],r['arm'])==(0,seed,'stack7_kd')];assert len(oldrec)==1;oldrec=oldrec[0];assert sha(parentp)==cfg['parent_sha256'][str(seed)]==oldrec['checkpoint_sha256'] and oldrec['checkpoint']==str(parentp) and parent['outer']==0 and parent['seed']==seed and parent['arm']=='stack7_kd' and parent['epochs']==40 and parent['training_ids']==dev and parent['calibration_ids']==cal and parent['held_ids']==held and parent['training_ids_sha256']==oldrec['training_ids_sha256']==ids_sha256(dev) and parent['calibration_ids_sha256']==oldrec['calibration_ids_sha256']==ids_sha256(cal) and parent['held_ids_sha256']==oldrec['held_ids_sha256']==ids_sha256(held) and parent['config_sha256']==cfg['old_config_sha256'] and parent['teacher_inputs_sha256']==sha(ROOT/cfg['teacher']);same_scaler(parent['geometry_preprocessing'],scale);initp=ROOT/cfg['initial'][f'o0_seed{seed}'];orderp=ROOT/cfg['orders'][f'o0_seed{seed}'];assert sha(initp)==parent['initial_sha256'] and sha(orderp)==parent['orders_sha256'];init=torch.load(initp,map_location='cpu',weights_only=False)
   with torch.random.fork_rng(devices=[]):torch.manual_seed(seed);rebuilt=FrozenViewHeadV2(2304,766,width=256).state_dict()
   assert set(init)==set(rebuilt) and all(torch.equal(init[k],rebuilt[k]) for k in init)
   with np.load(orderp,allow_pickle=False) as z:
    gen=torch.Generator().manual_seed(seed);expected=[torch.randperm(len(dev),generator=gen).numpy().astype(np.int32) for _ in range(40)];assert all(np.array_equal(z[f'epoch{i+1}'],expected[i]) for i in range(40))
   for arm in ARMS:
    key=f'o0_{arm}_seed{seed}';rec=next(x for x in runs if x['seed']==seed and x['arm']==arm);assert rec['checkpoint_sha256']==spec['checkpoint_sha256'][key] and sha(ROOT/rec['checkpoint'])==rec['checkpoint_sha256'];ck=torch.load(ROOT/rec['checkpoint'],map_location='cpu',weights_only=False);assert ck['outer']==0 and ck['seed']==seed and ck['arm']==arm and ck['epochs']==40 and ck['updates']==40*((len(dev)+63)//64) and ck['training_ids']==dev and ck['calibration_ids']==cal and ck['held_ids']==held and ck['training_ids_sha256']==ids_sha256(dev) and ck['calibration_ids_sha256']==ids_sha256(cal) and ck['held_ids_sha256']==ids_sha256(held) and ck['config_sha256']==sha(cp) and ck['source_sha256']==spec['producer_source_sha256'] and ck['initial_sha256']==sha(initp) and ck['orders_sha256']==sha(orderp) and ck['teacher_inputs_sha256']==sha(ROOT/cfg['teacher']) and ck['teacher_meta_in_sample_on_dev'] is True;expected_cache=cfg['original_cache'] if arm=='unadapted' else cfg['adapted_caches'][str(seed)];expected_complete=None if arm=='unadapted' else cfg['adapted_cache_completion'][str(seed)]['sha256'];assert ck['cache']==expected_cache and ck['cache_sha256']==sha(ROOT/expected_cache) and ck['adapted_complete_sha256']==expected_complete and rec['cache_sha256']==ck['cache_sha256'] and rec['completion_sha256']==expected_complete;same_scaler(ck['geometry_preprocessing'],scale)
    v=un if arm=='unadapted' else adapt[seed];p=predict(ck['model'],v[len(dev):],g[len(dev):]);assert np.array_equal(p,rz[key+'_raw']) and rec['replay_max_abs']==0;b=apply_block_calibration_v2(p,p[:,:10],recipes[key]);assert b.dtype==np.int8 and np.array_equal(b,bz[key+'_binary']);assert arm!='unadapted' or (np.array_equal(p,oz[f'o0_stack7_kd_seed{seed}_raw']) and np.array_equal(b,oz[f'o0_stack7_kd_seed{seed}_binary']));replayed[key]=p;binaries[key]=b
  # Labels enter only after every raw/checkpoint/binary gate passes.
  frame=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str}).set_index('item_id');yc0=frame.loc[cal,TARGET_COLUMNS].to_numpy();yh0=frame.loc[held,TARGET_COLUMNS].to_numpy();assert np.isin(yc0,(0,1)).all() and np.isin(yh0,(0,1)).all();yc,yh=yc0.astype(np.int8),yh0.astype(np.int8);comparisons=[]
  for seed in SEEDS:
   scores={}
   for arm in ARMS:
    key=f'o0_{arm}_seed{seed}';p=replayed[key];fresh=fit_block_calibration_v2(yc,p[:len(cal)],p[:len(cal),:10]);assert fresh==recipes[key];raw=p[len(cal):];b=binaries[key][len(cal):];q=fresh['quality'];recon=enforce_quality_consistency(raw,q['alpha'],q['rule']);sm,f,tp,fp,fn=manual(yh,b);stored=res['per_seed'][str(seed)][arm];assert all(abs(sm[k]-stored['score'][k])<=1e-12 for k in sm) and np.array_equal(f,stored['f1']) and np.array_equal(tp,stored['tp']) and np.array_equal(fp,stored['fp']) and np.array_equal(fn,stored['fn']) and np.array_equal(average_precision_score(yh,raw,average=None),stored['raw_ap']) and np.array_equal(average_precision_score(yh,recon,average=None),stored['reconciled_ap']);scores[arm]=sm
   prod=next(x for x in res['comparisons'] if x['seed']==seed);delta=scores['adapted']['score']-scores['unadapted']['score'];assert abs(delta-prod['score_delta'])<=1e-12 and abs(10*(scores['adapted']['quality_f1']-scores['unadapted']['quality_f1'])-prod['quality_points_delta'])<=1e-12 and abs(10*(scores['adapted']['artefacts_f1']-scores['unadapted']['artefacts_f1'])-prod['defect_points_delta'])<=1e-12;ci=bootstrap(yh,binaries[f'o0_adapted_seed{seed}'][len(cal):],binaries[f'o0_unadapted_seed{seed}'][len(cal):],spec['bootstrap_replicates'],spec['bootstrap_seed']);assert prod['bootstrap_reps']==ci['bootstrap_reps']
   assert prod['bootstrap_reps']==ci['bootstrap_reps'] and prod['bootstrap_seed']==ci['bootstrap_seed'] and np.allclose(prod['ci95'],ci['ci95'],rtol=0,atol=1e-12);comparisons.append({'training_seed':seed,'score_delta':delta,'quality_points_delta':prod['quality_points_delta'],'defect_points_delta':prod['defect_points_delta'],'paired_bootstrap':ci})
 assert sha(sp)==spec_start and sha(__file__)==audit_start and sha(cp)==spec['producer_config_sha256'] and sha(out/'results.json')==spec['producer_results_sha256'];assert all(sha(ROOT/p)==h for p,h in cfg['input_sha256'].items()) and all(sha(ROOT/p)==h for p,h in expected_stage.items())
 result={'status':'passed','all_four_full_raw_exact':True,'all_four_binary_exact':True,'old_kd_control_exact':True,'calibration_rows':1985,'comparisons':comparisons,'limitations':['Reused outer0 held; conditional fixed-prediction intervals.','No model refitting occurred in this audit.']};(sp.parent/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);main(p.parse_args().config)
