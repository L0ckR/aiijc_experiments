"""Label-staged matched global-semantic plus component-token CPU ablation."""
from __future__ import annotations
import argparse,copy,hashlib,json,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
from src.component_semantic_global_head import ComponentSemanticGlobalHead
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble,cleaned_geometry
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.metrics import competition_score,enforce_quality_consistency
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from src.nested_seven_contract import ids_sha256

ARMS=('zero','whole','part')
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ids_hash(ids):
 return ids_sha256(list(ids))
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def read_ids(path):
 ids=pd.read_csv(path,dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist()
 if len(ids)!=len(set(ids)):raise ValueError('duplicate IDs '+str(path))
 return ids
def select_cache(cache,ids_path,ids,width):
 loc=pd.Index(read_ids(ids_path)).get_indexer(ids)
 if (loc<0).any():raise ValueError('cache ID coverage')
 x=np.asarray(np.load(cache,mmap_mode='r')[loc],dtype=np.float32)
 if x.shape!=(len(ids),6,width) or not np.isfinite(x).all():raise ValueError('cache shape/finite')
 norm=np.linalg.norm(x,axis=-1,keepdims=True)
 if (norm<=0).any():raise ValueError('cache norm')
 return x/norm
def relation_tensor(z):
 valid=np.asarray(z['slot_valid'],bool);visual=np.asarray(z['visual_valid'],bool)
 rel=np.concatenate([z['slot_centroid'],z['slot_size'],z['slot_area_fraction'][:,None],z['occupancy'],valid[:,None],visual[:,None]],axis=-1).astype(np.float32)
 if rel.shape!=(9,15) or not np.isfinite(rel).all() or (visual&~valid).any():raise ValueError('component relation')
 rel[~valid]=0;return rel
def load_parts(cfg,ids):
 enc=json.loads(Path(cfg['encoder_config']).read_text());root=Path(enc['output'])/'items';complete=json.loads((root.parent/'complete.json').read_text())
 if complete['status']!='completed' or complete['labels_read'] is not False or complete['fit_performed'] is not False or complete['rows']!=3074 or [r['item_id'] for r in complete['records']]!=ids:raise ValueError('encoder completion contract')
 hashes={r['item_id']:r['artifact_sha256'] for r in complete['records']};whole=[];part=[];rel=[];slot=[];visual=[]
 for item in ids:
  path=root/(item+'.npz')
  if sha(path)!=hashes[item]:raise ValueError('component artifact changed '+item)
  with np.load(path,allow_pickle=False) as z:
   if z['item_id'].item()!=item:raise ValueError('component item ID')
   whole.append(z['control_tokens'].copy());part.append(z['candidate_tokens'].copy());rel.append(relation_tensor(z));slot.append(z['slot_valid'].copy());visual.append(z['visual_valid'].copy())
 out={'whole':np.stack(whole).astype(np.float32),'part':np.stack(part).astype(np.float32),'relation':np.stack(rel).astype(np.float32),'slot_valid':np.stack(slot).astype(bool),'visual_valid':np.stack(visual).astype(bool),'artifact_sha256':hashes,'encoder_complete_sha256':sha(root.parent/'complete.json')}
 if out['whole'].shape!=(len(ids),9,1536) or out['part'].shape!=out['whole'].shape:return (_ for _ in ()).throw(ValueError('part token shape'))
 return out
def labels(path,ids):
 df=pd.read_csv(path,dtype={'item_id':str},usecols=['item_id',*TARGET_COLUMNS]).set_index('item_id')
 if df.index.duplicated().any() or any(i not in df.index for i in ids):raise ValueError('labels ID')
 v=df.loc[ids,TARGET_COLUMNS].to_numpy()
 if v.shape!=(len(ids),11) or not np.isin(v,[0,1]).all():raise ValueError('labels binary before cast')
 return v.astype(np.int8)
def fixed_orders(seed,n):
 g=torch.Generator().manual_seed(seed);return [torch.randperm(n,generator=g).numpy().astype(np.int32) for _ in range(40)]
def arguments(tensors,arm,index):
 parts=tensors['zero'] if arm=='zero' else tensors[arm]
 return [tensors['global'][index],parts[index],tensors['geometry'][index],tensors['relation'][index],tensors['slot_valid'][index],tensors['visual_valid'][index]]
def predict(model,tensors,arm,index):
 model.eval();out=[]
 with torch.inference_mode():
  for b in index.split(64):out.append(torch.sigmoid(model(*arguments(tensors,arm,b))).cpu().numpy())
 p=np.concatenate(out)
 if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('prediction finite/range')
 return p
def evaluate(y,p,b,recipe):
 recon=enforce_quality_consistency(p,recipe['quality']['alpha'],recipe['quality']['rule'])
 return {'score':competition_score(y,b),'raw_ap':average_precision_score(y,p,average=None).tolist(),'reconciled_ap':average_precision_score(y,recon,average=None).tolist(),'label_f1':f1_score(y,b,average=None,zero_division=0).tolist(),'tp':((y==1)&(b==1)).sum(0).astype(int).tolist(),'fp':((y==0)&(b==1)).sum(0).astype(int).tolist(),'fn':((y==1)&(b==0)).sum(0).astype(int).tolist()}
def comparison_rows(by,seeds):
 rows=[]
 for seed in seeds:
  for left,right in [('part','whole'),('part','zero'),('whole','zero')]:
   rows.append({'seed':seed,'comparison':left+'-'+right,'score_delta':by[(seed,left)]['score']['score']-by[(seed,right)]['score']['score'],'quality_f1_delta':by[(seed,left)]['score']['quality_f1']-by[(seed,right)]['score']['quality_f1'],'artefacts_f1_delta':by[(seed,left)]['score']['artefacts_f1']-by[(seed,right)]['score']['artefacts_f1']})
 return rows
def merge_npz_payload(raw,frozen):
 for key in set(raw)&set(frozen):
  if not np.array_equal(raw[key],frozen[key]):raise ValueError('conflicting saved payload '+key)
 return {**raw,**frozen}
def check(cfg,path):
 expected={'epochs':40,'batch_size':64,'learning_rate':.0005,'weight_decay':.01,'threads':4,'width':128,'seeds':[42,43],'arms':list(ARMS)}
 if cfg['recipe']!=expected or cfg['config_path']!=str(path):raise ValueError('fixed recipe/config')
 required={'scripts/train_component_semantic_global_r02.py','src/component_semantic_global_head.py','src/component_context_head.py','src/tabular_pipeline.py','src/block_calibration_v2.py','src/calibration_thresholds.py','src/metrics.py','src/config.py','scripts/evaluate_dino_dense_depth_extended.py',cfg['manifest'],cfg['labels'],cfg['preprocessing'],cfg['encoder_config'],cfg['encoder_runner'],cfg['encoder_complete'],cfg['dino_cache'],cfg['dino_ids'],cfg['siglip_cache'],cfg['siglip_ids'],*(str(Path(cfg['data_root'])/f'train_{x}.csv') for x in ['features','topology','stat_v1'])}
 if not required.issubset(cfg['input_sha256']):raise ValueError('missing pins')
 for p,h in cfg['input_sha256'].items():
  if sha(p)!=h:raise ValueError('pin mismatch '+p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args();cfg=json.loads(args.config.read_text());check(cfg,args.config)
 out,models=Path(cfg['output']),Path(cfg['models'])
 if out.exists() or models.exists():raise FileExistsError('fresh outputs required')
 parts=json.loads(Path(cfg['manifest']).read_text())['parts'];train,cal,screen=[list(map(str,parts[k]['ids'])) for k in ('train','calibration','screen')];ids=train+cal+screen
 if [len(train),len(cal),len(screen)]!=[1553,500,1021] or len(set(ids))!=3074:raise ValueError('manifest')
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 dino=select_cache(cfg['dino_cache'],cfg['dino_ids'],ids,1536);sig=select_cache(cfg['siglip_cache'],cfg['siglip_ids'],ids,2304)
 global_views=np.concatenate([dino,sig],axis=-1)/np.sqrt(2.0)
 comp=load_parts(cfg,ids);scaler=json.loads(Path(cfg['preprocessing']).read_text())
 if scaler['fit_ids_sha256']!=ids_hash(train):raise ValueError('geometry scaler train1553')
 frame=cleaned_geometry(assemble(Path(cfg['data_root']),'train')[0]);geometry=transform_geometry(frame,ids,scaler)
 tensors={'global':torch.from_numpy(global_views.astype(np.float32)),'whole':torch.from_numpy(comp['whole']),'part':torch.from_numpy(comp['part']),'zero':torch.zeros_like(torch.from_numpy(comp['part'])),'geometry':torch.from_numpy(geometry),'relation':torch.from_numpy(comp['relation']),'slot_valid':torch.from_numpy(comp['slot_valid']),'visual_valid':torch.from_numpy(comp['visual_valid'])}
 if not all(torch.isfinite(v).all() for v in tensors.values()):raise ValueError('nonfinite input')
 # Training labels only; raw cal/screen tensors remain label-free until all six save/replay checks complete.
 ytrain=labels(cfg['labels'],train);positive=torch.from_numpy(((len(train)-ytrain.sum(0))/np.maximum(ytrain.sum(0),1))**.5).float().clamp(.75,6);criterion=torch.nn.BCEWithLogitsLoss(pos_weight=positive)
 out.mkdir(parents=True);models.mkdir(parents=True);write(out/'input_artifacts.json',{'component_artifact_sha256':comp['artifact_sha256'],'encoder_complete_sha256':comp['encoder_complete_sha256'],'global_contract':'DINO1536+SigLIP2304 each per-view L2 then concat/sqrt2','geometry_scaler':scaler})
 records=[];raw={'item_id':np.asarray(cal+screen,dtype='U36')};start=time.monotonic();ntrain=torch.arange(len(train));neval=torch.arange(len(train),len(ids))
 for seed in cfg['recipe']['seeds']:
  torch.manual_seed(seed);np.random.seed(seed);prototype=ComponentSemanticGlobalHead();initial=copy.deepcopy(prototype.state_dict());initial_path=models/f'initial_seed{seed}.pt';torch.save(initial,initial_path);initial_sha=sha(initial_path);orders=fixed_orders(seed,len(train));order_path=out/f'seed{seed}_orders.npz';np.savez_compressed(order_path,**{f'epoch{i+1}':o for i,o in enumerate(orders)})
  for arm in ARMS:
   torch.manual_seed(seed);np.random.seed(seed);model=ComponentSemanticGlobalHead();model.load_state_dict(initial,strict=True);optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=40);hist=[]
   for order in orders:
    model.train();losses=[]
    for off in range(0,len(order),64):
     take=torch.from_numpy(order[off:off+64]);optimizer.zero_grad(set_to_none=True);loss=criterion(model(*arguments(tensors,arm,take)),torch.from_numpy(ytrain[order[off:off+64]]).float())
     if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
     loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step();losses.append(float(loss.detach()))
    scheduler.step();hist.append(float(np.mean(losses)))
   ck=models/f'{arm}_seed{seed}.pt';torch.save({'model':model.state_dict(),'seed':seed,'arm':arm,'epochs':40,'training_ids':train,'calibration_ids':cal,'screen_ids':screen,'preprocessing':scaler,'initial_sha256':initial_sha,'orders_sha256':sha(order_path),'config_sha256':sha(args.config)},ck)
   p=predict(model,tensors,arm,neval);restored=ComponentSemanticGlobalHead();restored.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model'],strict=True);replay=predict(restored,tensors,arm,neval);err=float(np.abs(p-replay).max())
   if err!=0.:raise AssertionError('exact CPU replay')
   raw[f'{arm}_seed{seed}_raw']=p;records.append({'seed':seed,'arm':arm,'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'initial_state':str(initial_path),'initial_sha256':initial_sha,'orders_sha256':sha(order_path),'training_ids_sha256':ids_hash(train),'calibration_ids_sha256':ids_hash(cal),'screen_ids_sha256':ids_hash(screen),'updates':40*((len(train)+63)//64),'cpu_reload_replay_max_abs':err,'loss_history':hist})
 rawpath=out/'raw_all_arms_before_calibration_labels.npz';np.savez_compressed(rawpath,**raw);write(out/'training_runs_before_calibration.json',records)
 # Calibration labels only after all raw/replay outputs are persisted.
 frozen={'item_id':np.asarray(cal+screen,dtype='U36')};recipes=[]
 ycal=labels(cfg['labels'],cal)
 for r in records:
  p=raw[f"{r['arm']}_seed{r['seed']}_raw"];recipe=fit_block_calibration_v2(ycal,p[:len(cal)],p[:len(cal),:10]);b=apply_block_calibration_v2(p,p[:,:10],recipe);recipes.append({'seed':r['seed'],'arm':r['arm'],'recipe':recipe});frozen[f"{r['arm']}_seed{r['seed']}_binary"]=b
 frozenpath=out/'recipes_binaries_before_screen_labels.npz';np.savez_compressed(frozenpath,**frozen);write(out/'calibration_recipes.json',recipes)
 # Held labels only after every arm/seed recipe and binary is frozen.
 yscreen=labels(cfg['labels'],screen);by={}
 for r in records:
  p=raw[f"{r['arm']}_seed{r['seed']}_raw"];b=frozen[f"{r['arm']}_seed{r['seed']}_binary"];recipe=next(x['recipe'] for x in recipes if x['seed']==r['seed'] and x['arm']==r['arm']);r['screen']=evaluate(yscreen,p[len(cal):],b[len(cal):],recipe);by[(r['seed'],r['arm'])]=r['screen']
 comparisons=comparison_rows(by,cfg['recipe']['seeds'])
 np.savez_compressed(out/'predictions.npz',**merge_npz_payload(raw,frozen));write(out/'results.json',{'status':'completed','fits':6,'records':records,'comparisons':comparisons,'raw_sha256':sha(rawpath),'frozen_sha256':sha(frozenpath),'config_sha256':sha(args.config),'input_sha256':cfg['input_sha256'],'seconds':time.monotonic()-start,'protocol':'All arms share semantic global DINO+SigLIP views, geometry, relations and masks. Only nine component visual tokens vary: zero, whole-object control or own-part tokens. All six raw/replayed outputs precede calibration labels; all six recipes/binaries precede screen labels.','limitations':['Reused screen development data; no arm/seed selection, blend, refit, test inference or submission.','Old DINO-only component result is descriptive only because the global projection/input changed.']})
if __name__=='__main__':main()
