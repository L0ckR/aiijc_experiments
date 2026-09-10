"""Outer0 matched CPU KD refit for original versus completed last4 descriptors."""
import argparse,json,os,time
from pathlib import Path
import numpy as np,torch,pandas as pd
from scripts.train_nested_stack7_distill_r01 import cache_rows,prepare_geometry,loss_for_arm,read_labels,sha,write_json,metrics,fixed_orders
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.metrics import competition_score,enforce_quality_consistency
from scripts.train_nested_stack7_kd_good_weights_r01 import same_scaler
from src.nested_seven_contract import ids_sha256,validate_plan
from src.precision_contract import training_precision_contract

def pred(m,v,g):
 m.eval();o=[]
 with torch.inference_mode():
  for i in range(0,len(v),64):o.append(torch.sigmoid(m(torch.from_numpy(np.array(v[i:i+64],copy=True)),torch.from_numpy(np.array(g[i:i+64],copy=True)))).numpy())
 x=np.concatenate(o).astype(np.float64)
 if x.shape!=(len(v),11) or not np.isfinite(x).all() or (x<0).any() or (x>1).any():raise ValueError('raw')
 return x
def loadadapt(p,ids,wanted,canonical):
 x=np.load(p,mmap_mode='r');src=pd.read_csv(ids,dtype={'item_id':str}).item_id.astype(str).tolist()
 if x.shape!=(8964,6,2304) or x.dtype!=np.float16 or len(src)!=8964 or len(set(src))!=8964 or src!=canonical:raise ValueError('adapted cache contract')
 loc=pd.Index(src).get_indexer(wanted)
 if (loc<0).any() or len(set(wanted))!=len(wanted):raise ValueError('adapted requested IDs')
 y=np.array(x[loc],dtype=np.float32)
 if not np.isfinite(y).all():raise ValueError('adapted cache finite')
 return y
def bootstrap(y,a,b):
 rng=np.random.default_rng(20260910);v=[]
 for _ in range(2000):
  q=rng.choice(len(y),len(y),replace=True);v.append(competition_score(y[q],a[q])['score']-competition_score(y[q],b[q])['score'])
 return np.quantile(v,[.025,.975]).tolist()
def validate_original_kd(record, checkpoint, path, dev, cal, held, seed, cfg):
    required={"outer":0,"seed":seed,"arm":"stack7_kd","epochs":40,"training_ids":dev,"calibration_ids":cal,"held_ids":held,"training_ids_sha256":ids_sha256(dev),"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held),"config_sha256":cfg["old_config_sha256"],"teacher_inputs_sha256":cfg["teacher_sha256"]}
    if any(checkpoint.get(k)!=v for k,v in required.items()): raise ValueError("original KD checkpoint lineage")
    if record.get("checkpoint")!=str(path) or record.get("checkpoint_sha256")!=sha(path) or sha(path)!=cfg['parent_sha256'][str(seed)] or record.get("arm")!="stack7_kd" or record.get('outer')!=0 or record.get('seed')!=seed: raise ValueError("original KD record lineage")
    if record.get("initial_sha256")!=checkpoint.get("initial_sha256") or record.get("orders_sha256")!=checkpoint.get("orders_sha256"): raise ValueError("original KD init/order lineage")
    for key, artifact in (('initial_sha256',cfg['initial'][f'o0_seed{seed}']),('orders_sha256',cfg['orders'][f'o0_seed{seed}'])):
        if sha(artifact)!=checkpoint.get(key):raise ValueError('actual original init/order pin')
    for key, expected in (('updates',40*((len(dev)+63)//64)),('training_ids_sha256',ids_sha256(dev)),('calibration_ids_sha256',ids_sha256(cal)),('held_ids_sha256',ids_sha256(held)),('geometry_fit_ids_sha256',ids_sha256(dev))):
        if record.get(key)!=expected or checkpoint.get(key)!=expected:raise ValueError('original KD run/checkpoint metadata')
    if checkpoint.get('teacher_meta_in_sample_on_dev') is not True:raise ValueError('teacher scope')

def validate_audit(c):
    required=('gpu_independent_audit_results','gpu_independent_audit_config','gpu_continuation_results')
    if any(not c.get(k) for k in required):raise ValueError('unbound GPU audit paths')
    a=json.loads(Path(c['gpu_independent_audit_results']).read_text())
    if a.get('status')!='passed' or a.get('all_four_full_raw_exact') is not True or a.get('all_four_binary_exact') is not True:raise ValueError('GPU audit completion')
    ac=json.loads(Path(c['gpu_independent_audit_config']).read_text());r=json.loads(Path(c['gpu_continuation_results']).read_text())
    if r.get('status')!='completed' or r.get('fits')!=4 or ac.get('producer_results_sha256')!=sha(c['gpu_continuation_results']) or ac.get('producer_config_sha256')!=r.get('config_sha256') or ac.get('producer_source_sha256')!=r.get('source_sha256'):raise ValueError('audit producer binding')
    expected={f'o0_{arm}_seed{seed}' for arm in ('head','last4') for seed in (42,43)}
    recorded={f'o0_{x["arm"]}_seed{x["seed"]}':x['checkpoint_sha256'] for x in r['training_runs']}
    if len(r['training_runs'])!=4 or set(recorded)!=expected or ac.get('checkpoint_sha256')!=recorded:raise ValueError('audit checkpoint map')
    for seed in ('42','43'):
        rec=next(x for x in r['training_runs'] if x['seed']==int(seed) and x['arm']=='last4')
        if rec['checkpoint']!=c['last4_checkpoints'][seed] or rec['checkpoint_sha256']!=c['last4_checkpoint_sha256'][seed]:raise ValueError('same-seed adapted checkpoint')
    return ac

def verify_bound_artifacts(c):
    ac=validate_audit(c); completion=c['adapted_cache_completion']
    if not isinstance(completion,dict) or set(completion)!={'42','43'}: raise ValueError('bound audit/cache manifest')
    for seed in ('42','43'):
        q=completion[seed]; p=Path(q['path']);
        if sha(p)!=q['sha256']: raise ValueError('changed adapted completion')
        z=json.loads(p.read_text())
        required={'status':'completed','rows':8964,'shape':[8964,6,2304],'dtype':'float16','seed':int(seed),'checkpoint_sha256':c['last4_checkpoint_sha256'][seed]}
        if any(z.get(k)!=v for k,v in required.items()): raise ValueError('adapted completion schema')
        if sha(c['adapted_caches'][seed])!=z['descriptors_sha256'] or sha(c['adapted_ids'][seed])!=z['ids_sha256']: raise ValueError('adapted descriptor/ID hash')
        xp=Path(c['extraction_configs'][seed]);x=json.loads(xp.read_text())
        if z.get('config_sha256')!=sha(xp) or z.get('precision_contract')!=training_precision_contract():raise ValueError('adapted extraction config/precision')
        if x.get('seed')!=int(seed) or x.get('checkpoint_sha256')!=c['last4_checkpoint_sha256'][seed] or x.get('parent_config_sha256')!=ac['producer_config_sha256'] or x.get('independent_audit_results_sha256')!=sha(c['gpu_independent_audit_results']) or x.get('independent_audit_config_sha256')!=sha(c['gpu_independent_audit_config']):raise ValueError('adapted extraction lineage')
        if Path(x['output'])!=p.parent or p.parent/'descriptors.npy'!=Path(c['adapted_caches'][seed]) or p.parent/'ids.csv'!=Path(c['adapted_ids'][seed]):raise ValueError('adapted output paths')

def check_stage(pins):
    for path, expected in pins.items():
        if sha(path)!=expected:raise ValueError('staged artifact changed '+str(path))

def recheck(c,path,start):
    if sha(path)!=start: raise ValueError('config mutation')
    for p,h in c['input_sha256'].items():
        if sha(p)!=h: raise ValueError('changed pin '+p)
    verify_bound_artifacts(c)

def main(path):
 c=json.loads(path.read_text());start=sha(path)
 completion=c.get('adapted_cache_completion')
 if c.get('gpu_independent_audit_status')!='passed' or not isinstance(completion,dict) or set(completion)!={'42','43'} or any(not v.get('sha256') for v in completion.values()):raise ValueError('unbound cache/audit')
 expected={'outer':0,'seeds':[42,43],'arms':['unadapted','adapted'],'epochs':40,'batch_size':64,'threads':4,'interop_threads':1,'learning_rate':.0005,'weight_decay':.01,'temperature':2.,'hard_weight':.5,'soft_weight':.5,'gradient_clip':5.,'width':256,'adapted_descriptor_dtype':'float16','descriptor_batch_size':1,'adapted_backbone_blocks':[23,24,25,26]}
 if c.get('recipe')!=expected or c.get('bootstrap')!={'reps':2000,'seed':20260910,'comparison':'adapted-unadapted','blocks':['quality','weighted_defects']}:raise ValueError('fixed recipe')
 recheck(c,path,start)
 out,models=Path(c['output']),Path(c['models']);
 if out.exists() or models.exists():raise FileExistsError('fresh output');
 out.mkdir(parents=True);models.mkdir(parents=True);torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 plan=json.loads(Path(c['splits']).read_text());validate_plan(plan);o=plan['outer_splits'][0];dev,cal,held=[list(map(str,o[k])) for k in ('dev_ids','cal_ids','held_ids')];ids=dev+cal+held
 allids=pd.read_csv(c['labels'],dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist()
 if allids!=plan['item_ids'] or len(set(allids))!=8964 or list(map(len,(dev,cal,held)))!=[3976,1985,3003]:raise ValueError('canonical/split IDs')
 oldresults=json.loads(Path(c['original_kd_results']).read_text());oldruns=json.loads(Path(c['old_runs']).read_text())
 if sha(c['original_kd_config'])!=c['old_config_sha256'] or oldresults.get('config_sha256')!=c['old_config_sha256'] or oldresults.get('training_runs')!=oldruns or sha(c['teacher'])!=c['teacher_sha256']:raise ValueError('original results/config/teacher lineage')
 with np.load(c['old_predictions'],allow_pickle=False) as z:
  if z['o0_item_id'].astype(str).tolist()!=cal+held or z['pooled_item_id'].astype(str).tolist()!=allids:raise ValueError('old prediction IDs')
  oldpred={k:z[k].copy() for k in z.files if k.startswith('o0_stack7_kd_seed')}
 un=cache_rows(c['original_cache'],c['original_ids'],ids)
 teacher=np.load(c['teacher'],allow_pickle=False);
 if teacher['o0_item_id'].astype(str).tolist()!=dev:raise ValueError('teacher ids')
 t=teacher['o0_teacher_target_t2'].copy();teacher.close()
 if t.shape!=(3976,11) or t.dtype!=np.float32 or not np.isfinite(t).all() or (t<0).any() or (t>1).any():raise ValueError('teacher target')
 raw={'item_id':np.asarray(cal+held,dtype='U36')};runs=[];started=time.monotonic()
 for seed in (42,43):
  parent=torch.load(c['parents'][str(seed)],map_location='cpu',weights_only=False); hist=next((x for x in json.loads(Path(c['old_runs']).read_text()) if x.get('outer')==0 and x.get('seed')==seed and x.get('arm')=='stack7_kd'),None);
  if hist is None: raise ValueError('missing original KD record')
  init=torch.load(c['initial'][f'o0_seed{seed}'],map_location='cpu',weights_only=False)
  if parent['training_ids']!=dev or parent['calibration_ids']!=cal or parent['held_ids']!=held or parent['seed']!=seed:raise ValueError('parent lineage')
  validate_original_kd(hist,parent,Path(c['parents'][str(seed)]),dev,cal,held,seed,c)
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(seed);expected_init=FrozenViewHeadV2(2304,766,width=256).state_dict()
  if set(init)!=set(expected_init) or any(not torch.equal(init[k],expected_init[k]) for k in init):raise ValueError('original seed initialization')
  g,scale=prepare_geometry(c['data_root'],dev,cal+held)
  if scale['fit_ids_sha256']!=parent['geometry_preprocessing']['fit_ids_sha256'] or not same_scaler(scale,parent['geometry_preprocessing']):raise ValueError('scaler')
  with np.load(c['orders'][f'o0_seed{seed}'],allow_pickle=False) as z:orders=[z[f'epoch{i}'].copy() for i in range(1,41)]
  if any(not np.array_equal(a,b) for a,b in zip(orders,fixed_orders(seed,len(dev),40))):raise ValueError('original epoch orders')
  y=read_labels(c['labels'],dev);pw=torch.from_numpy(np.sqrt((len(y)-y.sum(0))/np.maximum(y.sum(0),1)).clip(.75,6).astype(np.float32));bce=torch.nn.BCEWithLogitsLoss(pos_weight=pw)
  caches={'unadapted':un,'adapted':loadadapt(c['adapted_caches'][str(seed)],c['adapted_ids'][str(seed)],ids,allids)}
  for arm,v in caches.items():
   usedcache=c['original_cache'] if arm=='unadapted' else c['adapted_caches'][str(seed)];cachehash=sha(usedcache);completehash=None if arm=='unadapted' else c['adapted_cache_completion'][str(seed)]['sha256']
   torch.manual_seed(seed);np.random.seed(seed);m=FrozenViewHeadV2(2304,766,width=256);m.load_state_dict(init,strict=True);opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40);updates=0
   for ep,order in enumerate(orders,1):
    m.train();losses=[]
    for st in range(0,len(order),64):
     q=order[st:st+64];loss=loss_for_arm(m(torch.from_numpy(v[q]),torch.from_numpy(g[q])),torch.from_numpy(y[q]).float(),torch.from_numpy(t[q]),bce,'stack7_kd',2.)
     if not torch.isfinite(loss):raise FloatingPointError('loss')
     opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);opt.step();updates+=1;losses.append(float(loss.detach()))
    sch.step()
    if ep%5==0:print(json.dumps({'pid':os.getpid(),'seed':seed,'arm':arm,'epoch':ep,'updates':updates,'loss':float(np.mean(losses))}),flush=True)
   if updates!=40*((len(dev)+63)//64):raise AssertionError('updates')
   ck=models/f'o0_{arm}_seed{seed}.pt';torch.save({'model':m.state_dict(),'outer':0,'seed':seed,'arm':arm,'epochs':40,'training_ids':dev,'calibration_ids':cal,'held_ids':held,'geometry_preprocessing':scale,'initial_sha256':sha(c['initial'][f'o0_seed{seed}']),'orders_sha256':sha(c['orders'][f'o0_seed{seed}']),'config_sha256':start,'updates':updates,'teacher_inputs_sha256':sha(c['teacher']),'cache':usedcache,'cache_sha256':cachehash,'adapted_complete_sha256':completehash,'training_ids_sha256':ids_sha256(dev),'calibration_ids_sha256':ids_sha256(cal),'held_ids_sha256':ids_sha256(held),'geometry_fit_ids_sha256':ids_sha256(dev),'teacher_meta_in_sample_on_dev':True,'source_sha256':sha(__file__)},ck)
   p=pred(m,v[len(dev):],g[len(dev):]);re=FrozenViewHeadV2(2304,766,width=256);re.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model']);err=float(np.abs(p-pred(re,v[len(dev):],g[len(dev):])).max())
   if err:raise AssertionError('replay')
   if arm=='unadapted' and not np.array_equal(p,oldpred[f'o0_stack7_kd_seed{seed}_raw']):raise AssertionError('exact old KD control')
   raw[f'o0_{arm}_seed{seed}_raw']=p;runs.append({'seed':seed,'arm':arm,'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'updates':updates,'replay_max_abs':err,'training_ids_sha256':ids_sha256(dev),'calibration_ids_sha256':ids_sha256(cal),'held_ids_sha256':ids_sha256(held),'teacher_inputs_sha256':sha(c['teacher']),'cache_sha256':cachehash,'completion_sha256':completehash})
 rawp=out/'raw_all_four_before_calibration.npz';np.savez_compressed(rawp,**raw);write_json(out/'raw_complete_before_calibration.json',{'raw_sha256':sha(rawp),'runs':runs,'config_sha256':start})
 # Calibration begins only after all four raw/reload artifacts exist.
 write_json(out/'staging_before_calibration.json',{'checkpoint_sha256':{r['checkpoint']:r['checkpoint_sha256'] for r in runs},'raw_sha256':sha(rawp),'config_sha256':start})
 stage={r['checkpoint']:r['checkpoint_sha256'] for r in runs};stage[str(rawp)]=sha(rawp)
 recheck(c,path,start);check_stage(stage)
 ycal=read_labels(c['labels'],cal);bins={'item_id':raw['item_id']};recipes={}
 for seed in (42,43):
  for arm in ('unadapted','adapted'):
   k=f'o0_{arm}_seed{seed}';recipes[k]=fit_block_calibration_v2(ycal,raw[k+'_raw'][:len(cal)],raw[k+'_raw'][:len(cal),:10]);bins[k+'_binary']=apply_block_calibration_v2(raw[k+'_raw'],raw[k+'_raw'][:,:10],recipes[k])
   if arm=='unadapted' and not np.array_equal(bins[k+'_binary'],oldpred[f'o0_stack7_kd_seed{seed}_binary']):raise AssertionError('exact old KD binary')
 bp=out/'binaries_before_held.npz';rp=out/'recipes.json';np.savez_compressed(bp,**bins);write_json(rp,recipes);write_json(out/'recipes_complete_before_held.json',{'raw_sha256':sha(rawp),'binaries_sha256':sha(bp),'recipes_sha256':sha(rp)})
 write_json(out/'staging_before_held.json',{'raw_sha256':sha(rawp),'binaries_sha256':sha(bp),'recipes_sha256':sha(rp),'config_sha256':start})
 stage.update({str(bp):sha(bp),str(rp):sha(rp)});recheck(c,path,start);check_stage(stage)
 yh=read_labels(c['labels'],held);result={'status':'completed','fits':4,'runs':runs,'per_seed':{},'comparisons':[],'seconds':time.monotonic()-started,'config_sha256':start,'input_sha256':c['input_sha256'],'raw_sha256':sha(rawp),'binaries_sha256':sha(bp),'recipes_sha256':sha(rp)}
 for seed in (42,43):
  row={}
  for arm in ('unadapted','adapted'):
   k=f'o0_{arm}_seed{seed}';p=raw[k+'_raw'][len(cal):];b=bins[k+'_binary'][len(cal):];row[arm]=metrics(yh,p,b,recipes[k])
  result['per_seed'][str(seed)]=row;result['comparisons'].append({'seed':seed,'comparison':'adapted-unadapted','score_delta':row['adapted']['score']['score']-row['unadapted']['score']['score'],'quality_points_delta':10*(row['adapted']['score']['quality_f1']-row['unadapted']['score']['quality_f1']),'defect_points_delta':10*(row['adapted']['score']['artefacts_f1']-row['unadapted']['score']['artefacts_f1']),'bootstrap_seed':20260910,'bootstrap_reps':2000,'conditional_fixed_predictions':True,'ci95':bootstrap(yh,bins[f'o0_adapted_seed{seed}_binary'][len(cal):],bins[f'o0_unadapted_seed{seed}_binary'][len(cal):])})
 recheck(c,path,start);check_stage(stage)
 result.update(source_sha256=sha(__file__),stage_sha256=stage,seconds=time.monotonic()-started,limitations=['Reused outer0 held; fixed-prediction intervals do not account for adaptive experiment search.','Comparison measures a supervised adapted representation with a refitted head, not a diagnosis of prior head undertraining.'])
 write_json(out/'results.json',result)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);main(a.parse_args().config)
