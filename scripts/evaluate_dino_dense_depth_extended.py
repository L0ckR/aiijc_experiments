"""Frozen extended inference and fixed binary splices; no fitting or recalibration."""
import argparse,gc,hashlib,json,os,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
from timm.layers import set_reentrant_ckpt
from src.config import TARGET_COLUMNS
from src.data_v2 import MultiViewDatasetStrict
from src.tabular_pipeline import assemble,cleaned_geometry
from src.precision_contract import training_precision_contract,apply_precision_contract
from src.block_calibration_v2 import apply_block_calibration_v2
from src.metrics import competition_score
from scripts.train_v2 import loader,seed_everything
from scripts.train_dino_dense_depth_screen import make_model
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.nested_seven_gpu_producer_v2 import read_fit_labels

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def transform_geometry(frame,ids,scaler):
 x=frame.loc[ids,scaler['columns']].replace([np.inf,-np.inf],np.nan).astype(float)
 x=x.fillna(pd.Series(scaler['median'],index=scaler['columns'])).to_numpy(np.float32)
 x=np.clip((x-np.asarray(scaler['mean'],np.float32))/np.asarray(scaler['std'],np.float32),-10,10)
 assert x.shape==(len(ids),766) and np.isfinite(x).all()
 return x

def splice(base,candidate,columns):
 out=np.array(base,copy=True);out[:,columns]=candidate[:,columns];others=[j for j in range(11) if j not in columns]
 assert np.array_equal(out[:,others],base[:,others]);return out

def run(c,mode):
 assert TARGET_COLUMNS[6:8]==['OUTPUT:partial','OUTPUT:scale'] and c['workers']==2
 out=Path(c['output']);out.mkdir(exist_ok=True)
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 old=json.loads(Path(c['model_config']).read_text());parts=json.loads(Path(old['manifest']).read_text())['parts'];known=[i for k in ('train','calibration','screen') for i in parts[k]['ids']];ids=c['predict_ids'];replay=c['replay_ids'];assert len(set(known))==3074 and len(ids)==5890 and len(set(ids))==5890 and not set(ids)&set(known) and replay==parts['screen']['ids'][:16]
 authoritative=pd.read_csv(c['labels'],usecols=['item_id'],dtype=str).item_id.tolist();assert len(authoritative)==8964 and set(ids)|set(known)==set(authoritative) and len(set(authoritative))==8964
 if mode=='predict':
  assert not (out/'predictions_complete.json').exists() and not (out/'progress.json').exists(),'Fresh inference required'
  for item,rec in c['images'].items():assert sha(rec['path'])==rec['sha256'],item
  torch.set_num_threads(2);set_reentrant_ckpt(False);seed_everything(42);apply_precision_contract(training_precision_contract());frame=cleaned_geometry(assemble(Path('data/AIC_data'),'train')[0]);all_ids=replay+ids;image_index={i:Path(c['images'][i]['path']) for i in all_ids};start=time.monotonic();records=[]
  for entry in c['models']:
   arm=entry['arm'];ck=torch.load(entry['checkpoint'],map_location='cpu',weights_only=False);assert ck['training_ids']==parts['train']['ids'] and ck['epochs']==3 and ck['pretrained_sha256']==old['recipe']['pretrained_sha256'];assert sha(entry['checkpoint'])==entry['checkpoint_sha256'];sc=ck['preprocessing'];g=transform_geometry(frame,all_ids,sc);geo=pd.DataFrame(g,columns=sc['columns']);geo.insert(0,'item_id',all_ids)
   model=make_model(old,entry['depth']);missing,unexpected=model.load_state_dict(ck['state'],strict=False);assert not unexpected and set(ck['state'])=={k for k,p in model.named_parameters() if p.requires_grad};model.eval();model.requires_grad_(False);torch.cuda.reset_peak_memory_stats();tf=cache_transform(json.loads(Path(old['cache_config']).read_text()))
   def data(which):
    ds=MultiViewDatasetStrict(pd.DataFrame({'item_id':which}),image_index,geo,336,False,'none');ds.transform=tf;return loader(ds,2,c['workers'])
   @torch.inference_mode()
   def infer_rows(which,stage):
    values=[];count=0
    for batch in data(which):
     p=torch.sigmoid(model(batch['images'].cuda(non_blocking=True),batch['geometry'].cuda(non_blocking=True))).float().cpu().numpy();assert np.isfinite(p).all();values.append(p);count+=len(p)
     assert torch.cuda.max_memory_allocated()<=c['max_vram_bytes'],'GPU cap'
     if count%128==0:
      progress={'status':'running','pid':os.getpid(),'arm':arm,'stage':stage,'rows':count,'seconds':time.monotonic()-start};write(out/'progress.json',progress);print(json.dumps(progress),flush=True)
    return np.concatenate(values)
   rp=infer_rows(replay,'known16_replay');cal=json.loads(Path(entry['calibration']).read_text());rb=apply_block_calibration_v2(rp,rp[:,:10],cal)
   with np.load(entry['known_predictions'],allow_pickle=False) as z:
    old_ids=z['item_id'].tolist();loc=[old_ids.index(i) for i in replay];reference=z['probability'][loc];reference_b=z['prediction'][loc]
   err=float(np.abs(rp-reference).max());assert err<=1e-6 and np.array_equal(rb,reference_b),('Replay gate',arm,err)
   p=infer_rows(ids,'extended');b=apply_block_calibration_v2(p,p[:,:10],cal);path=out/(arm+'_predictions.npz');np.savez_compressed(path,item_id=np.asarray(ids,dtype=str),probability=p,prediction=b,replay_item_id=np.asarray(replay,dtype=str),replay_probability=rp,replay_prediction=rb)
   rec={'arm':arm,'seed':entry['seed'],'depth':entry['depth'],'checkpoint_sha256':sha(entry['checkpoint']),'calibration_sha256':sha(entry['calibration']),'predictions_sha256':sha(path),'replay_max_abs':err,'replay_binary_exact':True,'rows':len(ids),'peak_allocated_bytes':torch.cuda.max_memory_allocated()};records.append(rec);write(out/'partial_replay.json',records);print(json.dumps(rec),flush=True);del model,ck,p,b;gc.collect();torch.cuda.empty_cache()
  for p,h in c['input_sha256'].items():assert sha(p)==h,p
  write(out/'predictions_complete.json',{'status':'completed','records':records,'labels_read':False,'seconds':time.monotonic()-start,'timestamp':time.time(),'config_sha256':sha(c['config_path']),'source_sha256':sha(__file__),'target_columns':TARGET_COLUMNS});write(out/'progress.json',{'status':'predictions_completed','pid':os.getpid()})
 elif mode=='evaluate':
  assert not (out/'results.json').exists();complete=json.loads((out/'predictions_complete.json').read_text());assert complete['status']=='completed' and len(complete['records'])==4 and complete['config_sha256']==sha(c['config_path']);arrays={}
  for rec in complete['records']:
   p=out/(rec['arm']+'_predictions.npz');assert sha(p)==rec['predictions_sha256']
   with np.load(p,allow_pickle=False) as z:arrays[(rec['seed'],rec['depth'])]=(z['probability'],z['prediction']);assert z['item_id'].tolist()==ids
  # Freeze the full prediction artifact and its hashes before opening any extended labels.
  y=read_fit_labels(c['labels'],ids);records=[];output={'item_id':np.asarray(ids,dtype=str)}
  for seed in (42,43):
   p4,b4=arrays[(seed,4)];p12,b12=arrays[(seed,12)];choices={'last4':(p4,b4),'all12':(p12,b12),'all10_defects_only':(splice(p4,p12,list(range(10))),splice(b4,b12,list(range(10)))),'partial_scale_only':(splice(p4,p12,[6,7]),splice(b4,b12,[6,7]))}
   base_score=competition_score(y,b4)
   for arm,(p,b) in choices.items():
    score=competition_score(y,b);records.append({'seed':seed,'arm':arm,'score':score,'delta_vs_last4':{k:score[k]-base_score[k] for k in score},'raw_ap':average_precision_score(y,p,average=None).tolist(),'label_f1':f1_score(y,b,average=None,zero_division=0).tolist(),'quality_binary_exact_vs_last4':bool(np.array_equal(b[:,-1],b4[:,-1]))});output[f'{arm}_{seed}_prediction']=b
  np.savez_compressed(out/'evaluated_binaries.npz',**output);write(out/'results.json',{'status':'completed','records':records,'rows':5890,'target_columns':TARGET_COLUMNS,'prediction_artifact_sha256':sha(out/'predictions_complete.json'),'evaluation_timestamp':time.time(),'config_sha256':sha(c['config_path']),'source_sha256':sha(__file__),'note':'Extended held-for-these-models; labels have project history, not pristine independent validation. Frozen calibration, no fit/tuning. Binary splices preserve finalquality exactly.'})
 else:raise ValueError(mode)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--mode',choices=['predict','evaluate'],required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());assert c['config_path']==a.config
 if (Path(c['output'])/('failure_'+a.mode+'.json')).exists():raise RuntimeError('Existing failed attempt; preserve it')
 if a.mode=='predict' and any((Path(c['output'])/p).exists() for p in ('progress.json','predictions_complete.json')):raise RuntimeError('Existing prediction execution; refuse overwrite')
 if a.mode=='evaluate' and (Path(c['output'])/'results.json').exists():raise RuntimeError('Existing evaluation; refuse overwrite')
 try:run(c,a.mode)
 except BaseException as e:
  out=Path(c['output']);out.mkdir(exist_ok=True);write(out/('failure_'+a.mode+'.json'),{'error':repr(e),'traceback':traceback.format_exc()});raise
