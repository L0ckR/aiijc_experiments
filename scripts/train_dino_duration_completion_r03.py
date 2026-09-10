"""Complete the fixed duration comparison using preserved seed42 and one new seed43 fit.
Original r02 remains failed; historical scalar gradient norms are descriptive here.
"""
import argparse,gc,hashlib,json,math,os,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
from timm.layers import set_reentrant_ckpt
from src.config import TARGET_COLUMNS
from src.dino_stat_net_v2 import DinoStatNetV2
from src.data_v2 import MultiViewDatasetStrict
from src.tabular_pipeline import assemble,cleaned_geometry
from src.precision_contract import training_precision_contract,apply_precision_contract
from src.training_contracts import microbatch_sizes,accumulation_weight,OptimizerUpdateAudit
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.metrics import competition_score,enforce_quality_consistency
from scripts.nested_seven_gpu_producer_v2 import load_external,read_fit_labels,warm_head
from scripts.refit_seven_gpu_producer import fit_geometry_frame
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.train_v2 import seed_everything,loader,infer

from scripts.train_dino_dense_depth_screen import sha,js,make_model,metrics
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from src.nested_seven_contract import ids_sha256

def split_ids(c):
 parts=json.loads(Path(c['manifest']).read_text())['parts']
 ids=pd.read_csv(c['labels'],usecols=['item_id'],dtype=str).item_id.tolist()
 folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id')
 assert len(ids)==len(set(ids))==8964 and folds.index.is_unique and set(folds.index)==set(ids)
 cal=parts['calibration']['ids'];held=[i for i in ids if int(folds.loc[i,'fold'])==0]
 tr=[i for i in ids if i not in set(cal+held)]
 assert list(map(len,[tr,cal,held]))==[5461,500,3003] and len(set(tr+cal+held))==8964 and set(tr+cal+held)==set(ids)
 assert set(parts['train']['ids']).issubset(tr)
 return tr,cal,held

def planned_orders(ids, seed, epochs=6, workers=2):
 # Use the actual DataLoader: worker-base-seed draws and persistent workers matter.
 dl=loader(list(range(len(ids))),2,workers,True,seed)
 orders=[[ids[int(i)] for batch in dl for i in batch] for _ in range(epochs)]
 del dl
 return orders

def schedule_learning_rates(epochs, base_lrs=(1e-5,5e-5)):
 return [[float(lr*.5*(1+math.cos(math.pi*epoch/epochs))) for lr in base_lrs] for epoch in range(epochs)]

def same_preprocessing(left, right):
 if set(left)!=set(right):return False
 return all(np.array_equal(np.asarray(left[k]),np.asarray(right[k])) if k in ('median','mean','std') else left[k]==right[k] for k in left)

def first_update_comparison(observed, reference, guard):
 assert guard == {'norm_rtol': 1e-5, 'norm_atol': 1e-6}, 'Unregistered norm tolerance'
 assert set(observed) == set(reference) == {'block_gradient_norms', 'sampled_parameter', 'parameter_max_update'}
 assert set(observed['block_gradient_norms']) == set(reference['block_gradient_norms']) == {'8', '9', '10', '11'}
 norms = {}
 for key in ('8', '9', '10', '11'):
  actual, expected = float(observed['block_gradient_norms'][key]), float(reference['block_gradient_norms'][key])
  finite_positive = math.isfinite(actual) and math.isfinite(expected) and actual > 0 and expected > 0
  difference = abs(actual - expected) if finite_positive else None
  limit = guard['norm_atol'] + guard['norm_rtol'] * abs(expected) if finite_positive else None
  norms[key] = {'actual': actual if math.isfinite(actual) else None, 'reference': expected if math.isfinite(expected) else None, 'absolute_difference': difference, 'limit': limit, 'pass': bool(finite_positive and difference <= limit)}
 update = observed['parameter_max_update']
 exact_update = math.isfinite(update) and update > 0 and update == reference['parameter_max_update']
 exact_name = observed['sampled_parameter'] == reference['sampled_parameter']
 return {'guard': guard, 'norms': norms, 'sampled_parameter_exact': bool(exact_name), 'parameter_max_update_exact': bool(exact_update), 'pass': bool(exact_name and exact_update and all(value['pass'] for value in norms.values())), 'scope': 'Engineering guard on four initial scalar norms; not a bound on component gradients or later trajectory.'}

def completion_update_check(comparison):
 # The new analysis requires valid measured gradients and the original sampled update,
 # not equality of reduction-order-sensitive historical norm scalars.
 return (comparison['sampled_parameter_exact'] and comparison['parameter_max_update_exact']
         and all(v['actual'] is not None and math.isfinite(v['actual']) and v['actual'] > 0
                 for v in comparison['norms'].values()))

def validate_reused_checkpoint(ck,c,tr,sc,warm_sha):
 assert ck['seed']==42 and ck['depth']==4 and ck['epochs']==6
 assert ck['training_ids']==tr and same_preprocessing(ck['preprocessing'],sc)
 assert ck['updates']=={'successful':4098,'skipped':0}
 assert ck['precision_contract']==training_precision_contract()
 assert ck['warm_sha256']==warm_sha and ck['pretrained_sha256']==c['recipe']['pretrained_sha256']
 assert ck['config_sha256']==c['reuse_config_sha256']

def run(c,config_path):
 assert c['first_update_guard']=={'norm_rtol':1e-5,'norm_atol':1e-6}
 assert c['completion_contract']=='preserve_seed42_train_seed43_nondeterministic_math_with_norm_diagnostic'
 execution_config_sha=sha(config_path)
 torch.use_deterministic_algorithms(False)
 assert not torch.are_deterministic_algorithms_enabled()
 assert c['epochs']==6 and c['microbatch']==2 and c['accumulation']==4 and c['expected_updates_per_arm']==4098
 assert c['seeds']==[42,43] and c['depths']==[4] and c['recipe']['warm_epochs']==40 and c['recipe']['epochs']==6
 assert c['workers']==2 and c['grad_scale']==1024
 assert c['backbone_lr']==1e-5 and c['head_lr']==5e-5 and c['weight_decay']==.01
 out=Path(c['output']);models=Path(c['models']);assert not (out/'progress.json').exists() and not (out/'results.json').exists(),'Existing execution';assert not models.exists() or not any(models.iterdir()),'Existing models'
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);set_reentrant_ckpt(False)
 tr,cal,held=split_ids(c);ids=tr+cal+held
 y=read_fit_labels(c['labels'],tr);sc=json.loads(Path(c['preprocessing_source']).read_text());assert sc['fit_ids_sha256']==ids_sha256(tr)
 g=transform_geometry(cleaned_geometry(assemble(Path('data/AIC_data'),'train')[0]),ids,sc);assert g.shape==(8964,766)
 source_records=json.loads(Path(c['source_results']).read_text())['records']
 plans={}
 for seed in c['seeds']:
  plans[seed]=planned_orders(tr,seed);old_orders=json.loads((Path(c['source_report'])/f'depth4_seed{seed}_orders.json').read_text())
  assert plans[seed][:3]==old_orders,'Historical first3 sample orders differ'
  js(out/f'planned_seed{seed}_orders.json',plans[seed])
 js(out/'planned_learning_rates.json',{'six_epoch':schedule_learning_rates(6),'source_three_epoch':schedule_learning_rates(3),'scope':'duration plus schedule, not identical first3 trajectory'})
 js(out/'preprocessing.json',sc);image_index={i:Path(c['image_root'])/(i+'.png') for i in ids};assert all(p.is_file() for p in image_index.values())
 image_hashes={i:sha(p) for i,p in image_index.items()};assert image_hashes==json.loads(Path(c['image_hashes_source']).read_text());js(out/'image_hashes.json',image_hashes)
 geometry=pd.DataFrame(g,columns=sc['columns']);geometry.insert(0,'item_id',ids);tf=pd.DataFrame(y,columns=TARGET_COLUMNS);tf.insert(0,'item_id',tr)
 train_ds=MultiViewDatasetStrict(tf,image_index,geometry,336,False,'none');eval_ds=MultiViewDatasetStrict(pd.DataFrame({'item_id':cal+held}),image_index,geometry,336,False,'none');transform=cache_transform(json.loads(Path(c['cache_config']).read_text()));train_ds.transform=transform;eval_ds.transform=transform
 eval_loader=loader(eval_ds,2,c['workers']);sizes=microbatch_sizes(len(tr),2);expected=math.ceil(len(sizes)/4)*6;assert expected==4098
 pw=torch.tensor(np.sqrt((len(y)-y.sum(0))/np.maximum(y.sum(0),1)).clip(.75,6),dtype=torch.float32,device='cuda');criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pw)
 start=time.monotonic();results=[];history=[]
 def record(stage,epoch,loss,**extra):
  rec={'stage':stage,'epoch':epoch,'loss':float(loss),'elapsed_seconds':time.monotonic()-start,**extra};history.append(rec);print(json.dumps(rec),flush=True);js(out/'progress.json',{'status':'running','pid':os.getpid(),'latest':rec,'history':history});js(out/'partial_results.json',results)
 for seed in c['seeds']:
  warm_path=Path(c['source_models'])/f'warm_{seed}.pt';warm=torch.load(warm_path,map_location='cpu',weights_only=False)
  assert warm['train_ids']==tr and warm['seed']==seed and same_preprocessing(warm['preprocessing'],sc) and warm['precision_contract']==training_precision_contract()
  head=warm['model'];warm_sha=sha(warm_path);baseline_record=next(x for x in source_records if x['arm']==f'depth4_seed{seed}')
  assert baseline_record['warm_sha256']==warm_sha
  record(f'warm_reuse_{seed}',0,0.,warm_sha256=warm_sha,warm_refit=False)
  gc.collect();torch.cuda.empty_cache()
  if seed == 42:
   ckpath=Path(c['reuse_checkpoint']);ck=torch.load(ckpath,map_location='cpu',weights_only=False)
   validate_reused_checkpoint(ck,c,tr,sc,warm_sha)
   reused_order=json.loads(Path(c['reuse_orders']).read_text());assert reused_order==plans[seed]
   with np.load(c['reuse_raw'],allow_pickle=False) as old:
    assert old['item_id'].astype(str).tolist()==cal+held
    p=old['probability'].copy();old_replay=old['replay_probability'].copy()
   assert p.shape==(3503,11) and np.isfinite(p).all() and np.array_equal(p,old_replay)
   seed_everything(seed);apply_precision_contract(training_precision_contract());model=make_model(c,4)
   missing,unexpected=model.load_state_dict(ck['state'],strict=False)
   assert not unexpected and not(set(ck['state'])&set(missing))
   assert set(ck['state'])=={k for k,v in model.named_parameters() if v.requires_grad}
   rp=infer(model,eval_loader,torch.device('cuda'));err=float(np.max(np.abs(p-rp)))
   assert err==0.0,('Preserved seed42 changed at inference',err)
   arm='depth4_seed42';np.savez_compressed(out/(arm+'_raw.npz'),item_id=np.asarray(cal+held,dtype=str),probability=p,replay_probability=rp)
   js(out/(arm+'_orders.json'),reused_order)
   reused_record=next(x for x in json.loads(Path(c['reuse_partial_results']).read_text()) if x['arm']==arm)
   assert reused_record['checkpoint_sha256']==sha(ckpath) and reused_record['updates']==ck['updates']
   rec=dict(reused_record);rec.update(checkpoint=str(ckpath),reload_max_abs=err,fit_origin='preserved_r02',fit_config_sha256=ck['config_sha256'],completion_inference_replayed=True)
   results.append(rec);record(arm,6,0.,completed_raw=True,fit_origin='preserved_r02',loss_not_recomputed=True)
   del model,ck,rp,p,old_replay;gc.collect();torch.cuda.empty_cache()
   continue
  for depth in c['depths']:
   seed_everything(seed);apply_precision_contract(training_precision_contract());model=make_model(c,depth,head);seed_everything(seed);apply_precision_contract(training_precision_contract());train_loader=loader(train_ds,2,c['workers'],True,seed)
   opt=torch.optim.AdamW([{'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':c['backbone_lr']},{'params':model.head.parameters(),'lr':c['head_lr']}],weight_decay=c['weight_decay']);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=6);scaler=torch.amp.GradScaler('cuda',init_scale=c['grad_scale']);audit=OptimizerUpdateAudit();torch.cuda.reset_peak_memory_stats();arm_start=time.monotonic();arm=f'depth{depth}_seed{seed}';orders=[];first_update=None
   for epoch in range(6):
    epoch_lrs=[pg['lr'] for pg in opt.param_groups];assert np.allclose(epoch_lrs,schedule_learning_rates(6)[epoch],rtol=1e-14,atol=0)
    model.train();model.backbone.eval();opt.zero_grad(set_to_none=True);loss_sum=0.;order=[]
    for step,b in enumerate(train_loader):
     n=len(b['item_id']);assert n==sizes[step];order.extend(b['item_id']);loss=criterion(model(b['images'].cuda(non_blocking=True),b['geometry'].cuda(non_blocking=True)),b['target'].cuda(non_blocking=True));assert torch.isfinite(loss)
     scaler.scale(loss*accumulation_weight(step,sizes,4)).backward();loss_sum+=float(loss.detach())*n
     if (step+1)%4==0 or step+1==len(sizes):
      scaler.unscale_(opt)
      if audit.successful==0:
       block_norms={}
       for bi in range(12-depth,12):
        grads=[v.grad.detach() for v in model.backbone.blocks[bi].parameters() if v.requires_grad and v.grad is not None]
        assert grads and all(torch.isfinite(v).all() for v in grads),('Missing/nonfinite block gradient',bi)
        gn=float(torch.sqrt(sum(v.float().square().sum() for v in grads)));assert math.isfinite(gn) and gn>0,('Invalid block gradient norm',bi);block_norms[str(bi)]=gn
       sampled_name,sampled_parameter=next(iter(model.backbone.blocks[12-depth].named_parameters()));sampled_before=sampled_parameter.detach().clone()
      norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5);assert torch.isfinite(norm) and norm>0,'Invalid gradient';before=scaler.get_scale();scaler.step(opt);scaler.update();audit.record_scaler(before,scaler.get_scale());assert audit.skipped==0,'Skipped update: fixed protocol fails'
      if first_update is None:
       delta=float((sampled_parameter.detach()-sampled_before).abs().max());assert math.isfinite(delta) and delta>0,'Earliest trainable block unchanged';first_update={'block_gradient_norms':block_norms,'sampled_parameter':f'backbone.blocks.{12-depth}.{sampled_name}','parameter_max_update':delta}
       comparison=first_update_comparison(first_update,baseline_record['first_update'],c['first_update_guard']);js(out/(arm+'_first_update_comparison.json'),{'observed':first_update,'reference':baseline_record['first_update'],**comparison,'historical_norm_gate_is_diagnostic':True,'completion_gate_pass':completion_update_check(comparison)});assert completion_update_check(comparison),'Invalid current gradients or sampled update';del sampled_before,sampled_parameter,grads
      opt.zero_grad(set_to_none=True);assert torch.cuda.max_memory_allocated()<=c['max_vram_bytes'],'GPU memory cap'
     if (step+1)%128==0:record(arm,epoch+1,loss_sum/len(order),microstep=step+1,updates=audit.as_dict())
    assert order==plans[seed][epoch],'Actual loader order differs from predeclared plan';orders.append(order);scheduler.step();record(arm,epoch+1,loss_sum/len(tr),updates=audit.as_dict(),epoch_learning_rates=epoch_lrs)
   audit.require_success(expected);assert audit.successful==expected
   train_seconds=time.monotonic()-arm_start;peak=torch.cuda.max_memory_allocated();keys={k for k,p in model.named_parameters() if p.requires_grad};state={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k in keys};ckpath=models/(arm+'.pt');torch.save({'state':state,'preprocessing':sc,'training_ids':tr,'depth':depth,'seed':seed,'epochs':6,'precision_contract':training_precision_contract(),'pretrained_sha256':c['recipe']['pretrained_sha256'],'warm_sha256':warm_sha,'config_sha256':sha(config_path),'input_sha256':c['input_sha256'],'updates':audit.as_dict(),'first_update':first_update},ckpath);js(out/(arm+'_orders.json'),orders)
   p=infer(model,eval_loader,torch.device('cuda'));assert p.shape==(3503,11) and np.isfinite(p).all();del model,opt,scaler,scheduler,state;gc.collect();torch.cuda.empty_cache()
   ck=torch.load(ckpath,map_location='cpu',weights_only=False);model=make_model(c,depth);missing,unexpected=model.load_state_dict(ck['state'],strict=False);assert not unexpected and not (set(ck['state'])&set(missing));assert set(ck['state'])=={k for k,v in model.named_parameters() if v.requires_grad};rp=infer(model,eval_loader,torch.device('cuda'));err=float(np.max(np.abs(p-rp)));assert err<=1e-6,('reload parity',err)
   # Persist every model and replayed raw prediction BEFORE any held metrics.
   np.savez_compressed(out/(arm+'_raw.npz'),item_id=np.asarray(cal+held,dtype=str),probability=p,replay_probability=rp)
   rec={'arm':arm,'seed':seed,'depth':depth,'training_seconds':train_seconds,'peak_allocated_bytes':peak,'updates':audit.as_dict(),'first_update':first_update,'warm_sha256':warm_sha,'checkpoint':str(ckpath),'checkpoint_sha256':sha(ckpath),'reload_max_abs':err,'fit_origin':'new_seed43_r03','fit_config_sha256':sha(config_path)};results.append(rec);record(arm,6,loss_sum/len(tr),completed_raw=True);del model,ck,rp;gc.collect();torch.cuda.empty_cache()
 js(out/'raw_complete.json',{'status':'completed','records':results,'held_labels_read':False,'training_rows':len(tr),'calibration_rows':len(cal),'held_rows':len(held),'raw_sha256':{v['arm']:sha(out/(v['arm']+'_raw.npz')) for v in results}})
 assert sha(config_path)==execution_config_sha
 for path,digest in c['input_sha256'].items():assert sha(path)==digest,path
 for rec in results:assert sha(rec['checkpoint'])==rec['checkpoint_sha256']
 assert {r['seed'] for r in results}=={42,43}
 yc=read_fit_labels(c['labels'],cal)
 # Calibration uses500 only. Both final six-epoch models and raw/checkpoint artifacts already persisted.
 for rec in results:
  arm=rec['arm']
  with np.load(out/(arm+'_raw.npz'),allow_pickle=False) as z:p=z['probability'];rp=z['replay_probability']
  recipe=fit_block_calibration_v2(yc,p[:500],p[:500,:10]);b=apply_block_calibration_v2(p,p[:,:10],recipe);rb=apply_block_calibration_v2(rp,rp[:,:10],recipe);assert np.array_equal(b,rb)
  np.savez_compressed(out/(arm+'_predictions.npz'),item_id=np.asarray(cal+held,dtype=str),probability=p,prediction=b,replay_probability=rp);js(out/(arm+'_calibration.json'),recipe);rec.update(calibration=recipe,reload_binary_exact=True)
 js(out/'calibration_complete.json',{'status':'completed','held_labels_read':False,'recipes':{v['arm']:v['calibration'] for v in results},'prediction_sha256':{v['arm']:sha(out/(v['arm']+'_predictions.npz')) for v in results},'recipe_sha256':{v['arm']:sha(out/(v['arm']+'_calibration.json')) for v in results}})
 yh=read_fit_labels(c['labels'],held)
 for rec in results:
  with np.load(out/(rec['arm']+'_predictions.npz'),allow_pickle=False) as z:p=z['probability'];b=z['prediction']
  rec['held']=metrics(yh,p[500:],b[500:],rec['calibration'])
 contrasts=[]
 for seed in c['seeds']:
  arm=f'depth4_seed{seed}'
  with np.load(Path(c['source_report'])/(arm+'_predictions.npz'),allow_pickle=False) as z:
   assert z['item_id'].astype(str).tolist()==cal+held
   old_b=z['prediction'][500:];old_p=z['probability'][500:]
  with np.load(out/(arm+'_predictions.npz'),allow_pickle=False) as z:new_b=z['prediction'][500:]
  old_score=competition_score(yh,old_b);new_score=competition_score(yh,new_b)
  contrasts.append({'training_seed':seed,'source_three_epoch':old_score,'six_epoch':new_score,'score_delta':new_score['score']-old_score['score'],'quality_contribution':10*(new_score['quality_f1']-old_score['quality_f1']),'weighted_defect_contribution':10*(new_score['artefacts_f1']-old_score['artefacts_f1'])})
 js(out/'fixed_contrasts.json',{'records':contrasts,'no_selection':True,'single_model_primary':True,'scope':'six-epoch duration plus cosine6 schedule versus saved3epoch/cosine3; historical reused development'})
 frozen=json.loads((out/'calibration_complete.json').read_text())
 raw_manifest=json.loads((out/'raw_complete.json').read_text())
 for rec in results:
  arm=rec['arm'];assert sha(out/(arm+'_raw.npz'))==raw_manifest['raw_sha256'][arm]
  assert sha(out/(arm+'_predictions.npz'))==frozen['prediction_sha256'][arm] and sha(out/(arm+'_calibration.json'))==frozen['recipe_sha256'][arm]
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 assert sha(config_path)==execution_config_sha and not torch.are_deterministic_algorithms_enabled()
 js(out/'results.json',{'status':'completed','records':results,'seconds':time.monotonic()-start,'source_hashes':c['input_sha256'],'config_sha256':sha(config_path),'target_columns':TARGET_COLUMNS,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'precision_contract':training_precision_contract(),'split_sizes':[5461,500,3003],'completion_provenance':{'seed42':'preserved completed r02 artifact, independently rerun inference','seed43':'new r03 fit with original nondeterministic mathematical recipe','r02_status':'failed unchanged','historical_scalar_norms':'descriptive, not historical equality gate'},'note':'Originalfold0 has prior project history; held for these fits, not pristine. Seeds are not independent datasets. Fixed sixth epoch/cal500. Comparison changes duration plus cosine schedule, not an exact optimizer resume.'});js(out/'progress.json',{'status':'completed','pid':os.getpid(),'elapsed_seconds':time.monotonic()-start})
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();c=json.loads(Path(args.config).read_text())
 if any((Path(c['output'])/name).exists() for name in ('progress.json','results.json','failure.json')):raise RuntimeError('Existing execution artifacts; refusing overwrite')
 if Path(c['models']).exists() and any(Path(c['models']).iterdir()):raise RuntimeError('Existing model artifacts; refusing overwrite')
 try:run(c,args.config)
 except BaseException as e:
  out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);js(out/'failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'time':time.time()});raise
