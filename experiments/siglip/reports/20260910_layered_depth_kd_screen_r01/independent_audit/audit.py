"""Independent CPU completion audit for the outer-1 layered-depth KD screen."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.metrics import enforce_quality_consistency
from src.nested_seven_contract import ids_sha256,validate_plan
from src.tabular_pipeline import assemble,cleaned_geometry

ARMS=('zero48','first48','layered48');SEEDS=(42,43);ROWS={'dev':1030,'cal':523,'held':1521}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def loadj(p):return json.loads(Path(p).read_text())
def same_state(a,b):
 assert set(a)==set(b)
 for k in a:
  if k in ('median','mean','std'):assert np.array_equal(np.asarray(a[k]),np.asarray(b[k])),k
  else:assert a[k]==b[k],k
def probability64(x):
 x=np.asarray(x,np.float32);return np.concatenate([torch.sigmoid(torch.from_numpy(x[i:i+64])).numpy() for i in range(0,len(x),64)]).astype(np.float64)
def selected_probability(z,full,pos):
 pos=np.asarray(pos,np.int64);assert z.shape==(len(pos),11) and len(set(pos.tolist()))==len(pos) and (pos>=0).all() and (pos<len(full)).all()
 x=np.array(full,np.float32,copy=True);x[pos]=z;return probability64(x)[pos]
def transform_depth(raw,state):
 raw=np.asarray(raw);mean,std=np.asarray(state['mean'],np.float64),np.asarray(state['std'],np.float64)
 assert raw.dtype==np.float64 and raw.shape[1:]==(48,) and np.isfinite(raw).all() and state['kind']=='depth48_dev_standard_clip10' and mean.shape==std.shape==(48,) and (std>0).all()
 return np.clip((raw-mean)/std,-10,10).astype(np.float32)
def arm_depth(x,arm):
 z=x.copy()
 if arm=='zero48':z.fill(0)
 elif arm=='first48':z[:,np.asarray([8*v+j for v in range(6) for j in range(4,8)])]=0
 else:assert arm=='layered48'
 return z
def geometry(root,ids,state):
 cols=list(state['columns']);med=np.asarray(state['median'],np.float32);mean=np.asarray(state['mean'],np.float32);std=np.asarray(state['std'],np.float32)
 assert state['kind']=='all_cleaned_fit_only' and med.shape==mean.shape==std.shape==(len(cols),) and (std>0).all()
 f=cleaned_geometry(assemble(Path(root),'train')[0]).loc[ids,cols].replace([np.inf,-np.inf],np.nan).astype(float).fillna(pd.Series(med,index=cols)).astype(np.float32)
 z=np.clip((f.to_numpy(np.float32)-mean)/std,-10,10).astype(np.float32);assert np.isfinite(z).all();return z
def views(cache,idcsv,wanted):
 ids=pd.read_csv(idcsv,dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist();take=pd.Index(ids).get_indexer(wanted);assert (take>=0).all()
 x=np.asarray(np.load(cache,mmap_mode='r')[take],np.float32);assert x.shape==(len(wanted),6,2304) and np.isfinite(x).all();return x
def base_logits(state,v,g):
 m=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256);m.load_state_dict(state,strict=True);m.eval();out=[]
 with torch.inference_mode():
  for i in range(0,len(v),64):out.append(m(torch.from_numpy(np.array(v[i:i+64],np.float32,copy=True)),torch.from_numpy(np.array(g[i:i+64],np.float32,copy=True))).numpy())
 z=np.concatenate(out).astype(np.float32);assert z.shape==(len(v),11) and np.isfinite(z).all();return z
def residual_logits(state,x):
 m=torch.nn.Sequential(torch.nn.Linear(48,64,bias=False),torch.nn.SiLU(),torch.nn.Linear(64,11,bias=False));m.load_state_dict(state,strict=True);m.eval();out=[]
 with torch.inference_mode():
  for i in range(0,len(x),64):out.append(m(torch.from_numpy(np.array(x[i:i+64],np.float32,copy=True))).numpy())
 z=np.concatenate(out).astype(np.float32);assert z.shape==(len(x),11) and np.isfinite(z).all();return z
def manual(y,b):
 assert b.dtype==np.int8 and np.isin(b,(0,1)).all() and np.isin(y,(0,1)).all();yb=y.astype(bool);bb=b.astype(bool);tp=(yb&bb).sum(0);fp=((~yb)&bb).sum(0);fn=(yb&(~bb)).sum(0);den=2*tp+fp+fn;f=np.divide(2*tp,den,out=np.zeros(11),where=den>0);support=yb[:,:10].sum(0);s={'quality_f1':float(f[10]),'artefacts_f1':float(f[:10]@support/support.sum())};s['score']=10*(s['quality_f1']+s['artefacts_f1']);return s,f,tp,fp,fn
def metric(y,p,b,r):
 s,f,tp,fp,fn=manual(y,b);q=enforce_quality_consistency(p,r['quality']['alpha'],r['quality']['rule']);return s,f,tp,fp,fn,average_precision_score(y,p,average=None),average_precision_score(y,q,average=None)
def bootstrap(y,a,b,seed,n):
 g=np.random.default_rng(seed);v=[]
 for _ in range(n):
  k=g.integers(0,len(y),len(y),endpoint=False);v.append(manual(y[k],a[k])[0]['score']-manual(y[k],b[k])[0]['score'])
 return {'bootstrap_reps':n,'bootstrap_seed':seed,'score_delta_ci95':np.quantile(v,[.025,.975]).tolist()}
def gate(out):
 names=('maps_before_labels.npz','input_provenance_before_labels.json','base_logits_before_labels.npz','raw_all_six_before_calibration_labels.npz','raw_logits_all_six_before_calibration_labels.npz','training_runs_before_calibration.json','raw_complete_before_calibration_labels.json','calibration_recipes.json','recipes_binaries_before_held_labels.npz','recipes_complete_before_held_labels.json','predictions.npz','results.json')
 assert all((out/x).is_file() for x in names);r=loadj(out/'results.json');assert r['status']=='completed' and r['fits']==6;return r
def main(sp):
 if (sp.parent/'results.json').exists():raise FileExistsError("Audit result already exists; use a fresh audit directory")
 spec=loadj(sp);cp=ROOT/spec['producer_config'];cfg=loadj(cp);out=ROOT/cfg['output'];res=gate(out)
 audit_config_sha256=sha(sp);assert spec['audit_source_sha256'] and sha(__file__)==spec['audit_source_sha256'];assert sha(cp)==spec['producer_config_sha256'] and sha(ROOT/spec['producer_source'])==spec['producer_source_sha256'];assert spec['producer_results_sha256'] and sha(out/'results.json')==spec['producer_results_sha256'] and res['config_sha256']==sha(cp) and res['input_sha256']==cfg['input_sha256']
 for p,h in cfg['input_sha256'].items():assert sha(ROOT/p)==h,p
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 plan=loadj(ROOT/cfg['splits']);validate_plan(plan);outer=next(x for x in plan['outer_splits'] if x['outer']==1);full_dev=list(map(str,outer['dev_ids']));full_ch=list(map(str,outer['cal_ids']+outer['held_ids']))
 with np.load(ROOT/cfg['depth_cache'],allow_pickle=False) as dz:
  depth_ids=dz['ids'].astype(str).tolist();depth_raw=np.asarray(dz['features'],np.float64);assert depth_raw.shape==(3074,48)
 present=set(depth_ids);parts={k:[str(x) for x in outer[k+'_ids'] if str(x) in present] for k in ROWS};assert {k:len(v) for k,v in parts.items()}==ROWS;selected=parts['dev']+parts['cal']+parts['held'];loc={x:i for i,x in enumerate(depth_ids)};depth_raw=depth_raw[[loc[x] for x in selected]]
 mapsp=out/'maps_before_labels.npz';provp=out/'input_provenance_before_labels.json';basep=out/'base_logits_before_labels.npz';frozen_start={p:sha(p) for p in (mapsp,provp,basep)};prov=loadj(provp);assert prov['status']=='preflight_passed' and prov['labels_parsed'] is False and prov['models_created'] is False and prov['config_sha256']==sha(cp) and prov['maps_sha256']==sha(mapsp) and prov['input_sha256']==cfg['input_sha256']
 with np.load(mapsp,allow_pickle=False) as mz:
  assert mz['dev_id'].astype(str).tolist()==parts['dev'] and mz['cal_id'].astype(str).tolist()==parts['cal'] and mz['held_id'].astype(str).tolist()==parts['held']
 with np.load(ROOT/cfg['teacher_inputs'],allow_pickle=False) as tz:
  tids=tz['o1_item_id'].astype(str).tolist();assert tids==full_dev;tp=tz['o1_teacher_probability'];tt=tz['o1_teacher_target_t2'];cl=np.clip(tp,1e-5,1-1e-5);rebuilt=(1/(1+np.exp(-np.log(cl/(1-cl))/2))).astype(np.float32);assert np.array_equal(tt,rebuilt)
  take=pd.Index(tids).get_indexer(parts['dev']);assert (take>=0).all()
 runs=loadj(out/'training_runs_before_calibration.json');assert len(runs)==6;runix={(r['seed'],r['arm']):r for r in runs};assert set(runix)==set((s,a) for s in SEEDS for a in ARMS)
 rawp=out/'raw_all_six_before_calibration_labels.npz';logp=out/'raw_logits_all_six_before_calibration_labels.npz';binp=out/'recipes_binaries_before_held_labels.npz';recp=out/'calibration_recipes.json';predp=out/'predictions.npz';rawstage=loadj(out/'raw_complete_before_calibration_labels.json');binstage=loadj(out/'recipes_complete_before_held_labels.json')
 assert rawstage['status']==binstage['status']=='completed' and rawstage['fits']==6 and rawstage['zero_exact_parent_raw'] is True and rawstage['depth_cache_sha256']==sha(ROOT/cfg['depth_cache']) and rawstage['base_logits_sha256']==sha(basep) and rawstage['raw_sha256']==binstage['raw_sha256']==res['raw_sha256']==sha(rawp) and rawstage['raw_logits_sha256']==res['raw_logits_sha256']==sha(logp) and rawstage['runs_sha256']==sha(out/'training_runs_before_calibration.json') and binstage['binaries_sha256']==res['binaries_sha256']==sha(binp) and binstage['recipes_sha256']==res['recipes_sha256']==sha(recp) and rawstage['config_sha256']==binstage['config_sha256']==sha(cp)
 recipes={(x['seed'],x['arm']):x['recipe'] for x in loadj(recp)};assert len(recipes)==6
 fullv_dev=views(ROOT/cfg['siglip_cache'],ROOT/cfg['siglip_ids'],full_dev);fullv_ch=views(ROOT/cfg['siglip_cache'],ROOT/cfg['siglip_ids'],full_ch);devloc={x:i for i,x in enumerate(full_dev)};chloc={x:i for i,x in enumerate(full_ch)};selch=np.asarray([chloc[x] for x in parts['cal']+parts['held']]);use=np.concatenate((np.asarray([devloc[x] for x in parts['dev']]),len(full_dev)+selch));replayed={};savedbin={}
 with np.load(basep,allow_pickle=False) as basez,np.load(rawp,allow_pickle=False) as rz,np.load(logp,allow_pickle=False) as lz,np.load(binp,allow_pickle=False) as bz,np.load(predp,allow_pickle=False) as pz,np.load(ROOT/cfg['old_predictions'],allow_pickle=False) as old:
  assert rz['item_id'].astype(str).tolist()==lz['item_id'].astype(str).tolist()==bz['item_id'].astype(str).tolist()==parts['cal']+parts['held'];assert basez['selected_item_id'].astype(str).tolist()==selected and basez['full_dev_item_id'].astype(str).tolist()==full_dev and basez['full_calheld_item_id'].astype(str).tolist()==full_ch
  for seed in SEEDS:
   parent=torch.load(ROOT/cfg['base_checkpoints'][str(seed)],map_location='cpu',weights_only=False);assert sha(ROOT/cfg['base_checkpoints'][str(seed)])==cfg['input_sha256'][cfg['base_checkpoints'][str(seed)]] and parent['seed']==seed and parent['outer']==1 and parent['arm']=='stack7_kd' and parent['updates']==2520 and parent['training_ids']==full_dev and parent['calibration_ids']+parent['held_ids']==full_ch and parent['teacher_inputs_sha256']==sha(ROOT/cfg['teacher_inputs'])
   gd=geometry(ROOT/cfg['data_root'],full_dev,parent['geometry_preprocessing']);gc=geometry(ROOT/cfg['data_root'],full_ch,parent['geometry_preprocessing']);zd=base_logits(parent['model'],fullv_dev,gd);zc=base_logits(parent['model'],fullv_ch,gc);assert np.array_equal(zd,basez[f'seed{seed}_full_dev_logits']) and np.array_equal(zc,basez[f'seed{seed}_full_calheld_logits']) and np.array_equal(probability64(zc),old[f'o1_stack7_kd_seed{seed}_raw']);base=np.concatenate((zd,zc))[use]
   assert np.array_equal(base,basez[f'seed{seed}_selected_logits']);gsel=np.concatenate((gd,gc))[use];assert parent['geometry_preprocessing']['fit_ids_sha256']==ids_sha256(full_dev)
   op=out/f'seed{seed}_orders.npz';ip=Path(cfg['models'])/f'residual_initial_seed{seed}.pt';initial=torch.load(ip,map_location='cpu',weights_only=False);assert spec['initial_sha256'][str(seed)]==sha(ip) and spec['orders_sha256'][str(seed)]==sha(op)
   gen=torch.Generator().manual_seed(seed)
   with np.load(op,allow_pickle=False) as oz:
    assert oz.files==[f'epoch{i+1}' for i in range(40)]
    for i in range(40):assert np.array_equal(oz[f'epoch{i+1}'],torch.randperm(len(parts['dev']),generator=gen).numpy().astype(np.int32))
   assert set(initial)=={'0.weight','2.weight'} and initial['0.weight'].shape==(64,48) and initial['2.weight'].shape==(11,64) and torch.count_nonzero(initial['2.weight'])==0;torch.manual_seed(seed);FrozenViewHeadV2(2304,gsel.shape[1],targets=11,width=256);rebuilt=torch.nn.Sequential(torch.nn.Linear(48,64,bias=False),torch.nn.SiLU(),torch.nn.Linear(64,11,bias=False));torch.nn.init.zeros_(rebuilt[2].weight);assert all(torch.equal(initial[k],rebuilt.state_dict()[k]) for k in initial)
   for arm in ARMS:
    rr=runix[seed,arm];ckp=Path(rr['checkpoint']);assert rr['cpu_replay_logits_exact'] is True and rr['updates']==680 and rr['base_checkpoint']==cfg['base_checkpoints'][str(seed)] and rr['base_checkpoint_sha256']==sha(ROOT/cfg['base_checkpoints'][str(seed)]) and rr['training_ids_sha256']==ids_sha256(parts['dev']) and rr['calibration_ids_sha256']==ids_sha256(parts['cal']) and rr['held_ids_sha256']==ids_sha256(parts['held']) and rr['initial_sha256']==sha(ip) and rr['orders_sha256']==sha(op);assert spec['checkpoint_sha256'][f'{arm}_seed{seed}']==sha(ckp)==rr['checkpoint_sha256'];ck=torch.load(ckp,map_location='cpu',weights_only=False);assert set(ck)=={'base_checkpoint','base_checkpoint_sha256','residual','seed','arm','epochs','updates','training_ids','calibration_ids','held_ids','training_ids_sha256','calibration_ids_sha256','held_ids_sha256','base_geometry_preprocessing','depth_preprocessing','initial_sha256','orders_sha256','teacher_inputs_sha256','config_sha256'} and set(ck['residual'])=={'0.weight','2.weight'};assert ck['seed']==seed and ck['arm']==arm and ck['epochs']==40 and ck['updates']==680 and ck['config_sha256']==sha(cp) and ck['base_checkpoint']==cfg['base_checkpoints'][str(seed)] and ck['base_checkpoint_sha256']==sha(ROOT/cfg['base_checkpoints'][str(seed)]) and ck['teacher_inputs_sha256']==sha(ROOT/cfg['teacher_inputs']) and ck['training_ids']==parts['dev'] and ck['calibration_ids']==parts['cal'] and ck['held_ids']==parts['held'] and ck['training_ids_sha256']==ids_sha256(parts['dev']) and ck['calibration_ids_sha256']==ids_sha256(parts['cal']) and ck['held_ids_sha256']==ids_sha256(parts['held']) and ck['initial_sha256']==sha(ip) and ck['orders_sha256']==sha(op);same_state(ck['base_geometry_preprocessing'],parent['geometry_preprocessing'])
    d=transform_depth(depth_raw,ck['depth_preprocessing']);assert ck['depth_preprocessing']['kind']=='depth48_dev_standard_clip10' and np.array_equal(np.asarray(ck['depth_preprocessing']['mean']),depth_raw[:ROWS['dev']].mean(0,dtype=np.float64));expected_std=depth_raw[:ROWS['dev']].std(0,dtype=np.float64).clip(1e-6);assert np.array_equal(np.asarray(ck['depth_preprocessing']['std']),expected_std);d=arm_depth(d,arm);resid=residual_logits(ck['residual'],d);assert np.array_equal(resid,residual_logits(ck['residual'],d)) and (arm!='zero48' or np.array_equal(resid,np.zeros_like(resid)))
    logits=base[len(parts['dev']):]+resid[len(parts['dev']):];prob=selected_probability(logits,zc,selch);key=f'{arm}_seed{seed}';assert np.array_equal(logits,lz[key+'_logits']) and np.array_equal(prob,rz[key+'_raw']) and np.array_equal(prob,pz[key+'_raw']);binary=apply_block_calibration_v2(prob,prob[:,:10],recipes[seed,arm]);assert binary.dtype==np.int8 and np.isin(binary,(0,1)).all() and np.array_equal(binary,bz[key+'_binary']) and np.array_equal(binary,pz[key+'_binary']);assert arm!='zero48' or np.array_equal(prob,old[f'o1_stack7_kd_seed{seed}_raw'][selch]);replayed[seed,arm]=prob;savedbin[seed,arm]=binary
  # Calibration and held labels are accessed only after all six raw/checkpoint replays.
  labels=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str}).set_index('item_id');yc0=labels.loc[parts['cal'],TARGET_COLUMNS].to_numpy();yh0=labels.loc[parts['held'],TARGET_COLUMNS].to_numpy();assert np.isin(yc0,(0,1)).all() and np.isin(yh0,(0,1)).all();yc,yh=yc0.astype(np.int8),yh0.astype(np.int8);comparisons=[]
  for seed in SEEDS:
   vals={}
   for arm in ARMS:
    p=replayed[seed,arm];recipe=fit_block_calibration_v2(yc,p[:ROWS['cal']],p[:ROWS['cal'],:10]);assert recipe==recipes[seed,arm];m=metric(yh,p[ROWS['cal']:],savedbin[seed,arm][ROWS['cal']:],recipe);stored=res['metrics'][str(seed)][arm];assert all(abs(m[0][k]-stored['score'][k])<=1e-12 for k in m[0]) and np.array_equal(m[1],stored['f1']) and np.array_equal(m[2],stored['tp']) and np.array_equal(m[3],stored['fp']) and np.array_equal(m[4],stored['fn']) and np.array_equal(m[5],stored['raw_ap']) and np.array_equal(m[6],stored['reconciled_ap']);vals[arm]=m[0]
   for base,off in (('first48',0),('zero48',1)):
    prod=next(x for x in res['comparisons'] if x['seed']==seed and x['comparison']==f'layered48-{base}');delta=vals['layered48']['score']-vals[base]['score'];assert abs(prod['score_delta']-delta)<=1e-12 and abs(prod['quality_f1_delta']-(vals['layered48']['quality_f1']-vals[base]['quality_f1']))<=1e-12 and abs(prod['weighted_defect_f1_delta']-(vals['layered48']['artefacts_f1']-vals[base]['artefacts_f1']))<=1e-12;ci=bootstrap(yh,savedbin[seed,'layered48'][ROWS['cal']:],savedbin[seed,base][ROWS['cal']:],20260910+seed*10+off,spec['bootstrap_replicates']);assert ci['bootstrap_seed']==prod['bootstrap_seed'] and ci['bootstrap_reps']==prod['bootstrap_reps'] and np.allclose(ci['score_delta_ci95'],prod['score_delta_ci95'],rtol=0,atol=1e-12);comparisons.append({'training_seed':seed,'comparison':f'layered48-{base}','score_delta':delta,'quality_f1_delta':prod['quality_f1_delta'],'weighted_defect_f1_delta':prod['weighted_defect_f1_delta'],'paired_bootstrap':ci})
 for p,h in ((rawp,res['raw_sha256']),(logp,res['raw_logits_sha256']),(binp,res['binaries_sha256']),(recp,res['recipes_sha256']),(out/'results.json',spec['producer_results_sha256'])):assert sha(p)==h
 assert all(sha(p)==h for p,h in frozen_start.items()) and sha(predp)==spec['predictions_sha256']
 for p,h in cfg['input_sha256'].items():assert sha(ROOT/p)==h,p
 for seed in SEEDS:
  assert sha(Path(cfg['models'])/f'residual_initial_seed{seed}.pt')==spec['initial_sha256'][str(seed)] and sha(out/f'seed{seed}_orders.npz')==spec['orders_sha256'][str(seed)]
 for rr in runs:assert sha(Path(rr['checkpoint']))==spec['checkpoint_sha256'][f"{rr['arm']}_seed{rr['seed']}"]
 assert sha(cp)==spec['producer_config_sha256'] and sha(ROOT/spec['producer_source'])==spec['producer_source_sha256'] and sha(sp)==audit_config_sha256 and sha(__file__)==spec['audit_source_sha256']
 (sp.parent/'results.json').write_text(json.dumps({'status':'passed','audit_source_sha256':spec['audit_source_sha256'],'audit_config_sha256':audit_config_sha256,'producer_source_sha256':spec['producer_source_sha256'],'producer_config_sha256':spec['producer_config_sha256'],'producer_results_sha256':spec['producer_results_sha256'],'six_checkpoint_raw_replays_exact':True,'six_binary_replays_exact':True,'full_parent_base_replays_exact':2,'zero_parent_raw_exact':True,'comparisons':comparisons,'limitations':['Single reused outer-1 intersection screen; conditional inference only.','The frozen parent teacher/meta model is in-sample on its outer-1 dev.']},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);main(p.parse_args().config)
