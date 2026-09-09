"""Fixed last4 versus all12 dense DINO screen; train-only warm/scaler, final epoch only."""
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

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def js(p,v):
 def default(x):
  if isinstance(x,np.ndarray):return x.tolist()
  if isinstance(x,np.generic):return x.item()
  raise TypeError(type(x).__name__)
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,default=default,allow_nan=False)+'\n');tmp.replace(p)
def make_model(c,depth,head=None):
 m=DinoStatNetV2(766,336,False,depth,backbone=c['recipe']['backbone']);load_external(m.backbone,c['recipe'])
 if head is not None:m.head.load_state_dict(head,strict=True)
 m.backbone.set_grad_checkpointing(True)
 return m.cuda()
def metrics(y,p,b,recipe):
 q=recipe['quality'];rec=enforce_quality_consistency(p,q['alpha'],q['rule'])
 return {'score':competition_score(y,b),'raw_ap':average_precision_score(y,p,average=None).tolist(),'reconciled_ap':average_precision_score(y,rec,average=None).tolist(),'label_f1':f1_score(y,b,average=None,zero_division=0).tolist()}
def run(c,config_path):
 assert c['epochs']==3 and c['microbatch']==2 and c['accumulation']==4 and c['expected_updates_per_arm']==585
 assert c['seeds']==[42,43] and c['depths']==[4,12] and c['recipe']['warm_epochs']==40
 out=Path(c['output']);models=Path(c['models']);assert not (out/'progress.json').exists() and not (out/'results.json').exists(),'Existing execution';assert not models.exists() or not any(models.iterdir()),'Existing models'
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);set_reentrant_ckpt(False)
 parts=json.loads(Path(c['manifest']).read_text())['parts'];tr=parts['train']['ids'];cal=parts['calibration']['ids'];held=parts['screen']['ids'];ids=tr+cal+held
 assert list(map(len,[tr,cal,held]))==[1553,500,1021] and len(set(ids))==3074
 y=read_fit_labels(c['labels'],tr);g,sc=fit_geometry_frame(cleaned_geometry(assemble(Path('data/AIC_data'),'train')[0]),tr,cal+held,'all_cleaned_fit_only');assert g.shape==(3074,766)
 js(out/'preprocessing.json',sc);image_index={i:Path(c['image_root'])/(i+'.png') for i in ids};assert all(p.is_file() for p in image_index.values())
 image_hashes={i:sha(p) for i,p in image_index.items()};js(out/'image_hashes.json',image_hashes)
 geometry=pd.DataFrame(g,columns=sc['columns']);geometry.insert(0,'item_id',ids);tf=pd.DataFrame(y,columns=TARGET_COLUMNS);tf.insert(0,'item_id',tr)
 train_ds=MultiViewDatasetStrict(tf,image_index,geometry,336,False,'none');eval_ds=MultiViewDatasetStrict(pd.DataFrame({'item_id':cal+held}),image_index,geometry,336,False,'none');transform=cache_transform(json.loads(Path(c['cache_config']).read_text()));train_ds.transform=transform;eval_ds.transform=transform
 eval_loader=loader(eval_ds,2,c['workers']);sizes=microbatch_sizes(len(tr),2);expected=math.ceil(len(sizes)/4)*3;assert expected==585
 pw=torch.tensor(np.sqrt((len(y)-y.sum(0))/np.maximum(y.sum(0),1)).clip(.75,6),dtype=torch.float32,device='cuda');criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pw)
 start=time.monotonic();results=[];history=[]
 def record(stage,epoch,loss,**extra):
  rec={'stage':stage,'epoch':epoch,'loss':float(loss),'elapsed_seconds':time.monotonic()-start,**extra};history.append(rec);print(json.dumps(rec),flush=True);js(out/'progress.json',{'status':'running','pid':os.getpid(),'latest':rec,'history':history});js(out/'partial_results.json',results)
 for seed in c['seeds']:
  seed_everything(seed);apply_precision_contract(training_precision_contract());head=warm_head(c['recipe'],tr,g[:1553],y,seed,'cuda',lambda stage,epoch,loss:record(f'warm_{seed}',epoch,loss));warm_path=models/f'warm_{seed}.pt';torch.save({'model':head,'preprocessing':sc,'train_ids':tr,'seed':seed,'precision_contract':training_precision_contract()},warm_path);warm_sha=sha(warm_path)
  gc.collect();torch.cuda.empty_cache()
  for depth in c['depths']:
   seed_everything(seed);apply_precision_contract(training_precision_contract());model=make_model(c,depth,head);seed_everything(seed);apply_precision_contract(training_precision_contract());train_loader=loader(train_ds,2,c['workers'],True,seed)
   opt=torch.optim.AdamW([{'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':1e-5},{'params':model.head.parameters(),'lr':5e-5}],weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=3);scaler=torch.amp.GradScaler('cuda',init_scale=c['grad_scale']);audit=OptimizerUpdateAudit();torch.cuda.reset_peak_memory_stats();arm_start=time.monotonic();arm=f'depth{depth}_seed{seed}';orders=[];first_update=None
   for epoch in range(3):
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
       delta=float((sampled_parameter.detach()-sampled_before).abs().max());assert math.isfinite(delta) and delta>0,'Earliest trainable block unchanged';first_update={'block_gradient_norms':block_norms,'sampled_parameter':f'backbone.blocks.{12-depth}.{sampled_name}','parameter_max_update':delta};del sampled_before,sampled_parameter,grads
      opt.zero_grad(set_to_none=True);assert torch.cuda.max_memory_allocated()<=c['max_vram_bytes'],'GPU memory cap'
     if (step+1)%128==0:record(arm,epoch+1,loss_sum/len(order),microstep=step+1,updates=audit.as_dict())
    assert sorted(order)==sorted(tr);orders.append(order);scheduler.step();record(arm,epoch+1,loss_sum/1553,updates=audit.as_dict())
   audit.require_success(expected);assert audit.successful==expected
   train_seconds=time.monotonic()-arm_start;peak=torch.cuda.max_memory_allocated();keys={k for k,p in model.named_parameters() if p.requires_grad};state={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k in keys};ckpath=models/(arm+'.pt');torch.save({'state':state,'preprocessing':sc,'training_ids':tr,'depth':depth,'seed':seed,'epochs':3,'precision_contract':training_precision_contract(),'pretrained_sha256':c['recipe']['pretrained_sha256'],'warm_sha256':warm_sha,'config_sha256':sha(config_path),'input_sha256':c['input_sha256'],'updates':audit.as_dict(),'first_update':first_update},ckpath);js(out/(arm+'_orders.json'),orders)
   p=infer(model,eval_loader,torch.device('cuda'));assert p.shape==(1521,11) and np.isfinite(p).all();del model,opt,scaler,scheduler,state;gc.collect();torch.cuda.empty_cache()
   ck=torch.load(ckpath,map_location='cpu',weights_only=False);model=make_model(c,depth);missing,unexpected=model.load_state_dict(ck['state'],strict=False);assert not unexpected and not (set(ck['state'])&set(missing));assert set(ck['state'])=={k for k,v in model.named_parameters() if v.requires_grad};rp=infer(model,eval_loader,torch.device('cuda'));err=float(np.max(np.abs(p-rp)));assert err<=1e-6,('reload parity',err)
   # Both held label arrays are opened only after fixed training and raw reload gate.
   yc=read_fit_labels(c['labels'],cal);yh=read_fit_labels(c['labels'],held);recipe=fit_block_calibration_v2(yc,p[:500],p[:500,:10]);b=apply_block_calibration_v2(p,p[:,:10],recipe);rb=apply_block_calibration_v2(rp,rp[:,:10],recipe);assert np.array_equal(b,rb)
   np.savez_compressed(out/(arm+'_predictions.npz'),item_id=np.asarray(cal+held,dtype=str),probability=p,prediction=b,replay_probability=rp);js(out/(arm+'_calibration.json'),recipe)
   rec={'arm':arm,'seed':seed,'depth':depth,'training_seconds':train_seconds,'peak_allocated_bytes':peak,'updates':audit.as_dict(),'first_update':first_update,'warm_sha256':warm_sha,'checkpoint':str(ckpath),'checkpoint_sha256':sha(ckpath),'reload_max_abs':err,'reload_binary_exact':True,'calibration':recipe,'screen':metrics(yh,p[500:],b[500:],recipe),'calibration_in_sample':metrics(yc,p[:500],b[:500],recipe)};results.append(rec);record(arm,3,loss_sum/1553,completed=True);del model,ck,rp;gc.collect();torch.cuda.empty_cache()
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 js(out/'results.json',{'status':'completed','records':results,'seconds':time.monotonic()-start,'source_hashes':c['input_sha256'],'config_sha256':sha(config_path),'target_columns':TARGET_COLUMNS,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'precision_contract':training_precision_contract(),'split_sizes':[1553,500,1021],'note':'Reused development screen; seeds are not independent datasets. Last epoch fixed, cal500 only. Dense block depth is paired difference.'});js(out/'progress.json',{'status':'completed','pid':os.getpid(),'elapsed_seconds':time.monotonic()-start})
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();c=json.loads(Path(args.config).read_text())
 if any((Path(c['output'])/name).exists() for name in ('progress.json','results.json','failure.json')):raise RuntimeError('Existing execution artifacts; refusing overwrite')
 if Path(c['models']).exists() and any(Path(c['models']).iterdir()):raise RuntimeError('Existing model artifacts; refusing overwrite')
 try:run(c,args.config)
 except BaseException as e:
  out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);js(out/'failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'time':time.time()});raise
