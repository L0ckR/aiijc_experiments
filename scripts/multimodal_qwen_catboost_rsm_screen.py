"""Fixed direct-feature CatBoost screen: SigLIP+DINO+geometry, with/without Qwen."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(k,"4")
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
sys.path.insert(0,str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency,optimize_quality_blend

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def pool(cache,ids):
 cache=Path(cache); meta=json.loads((cache/'train_complete.json').read_text()); raw=np.load(cache/'train.npy',mmap_mode='r',allow_pickle=False); got=pd.read_csv(cache/'train_ids.csv',dtype={'item_id':str}).item_id
 ix=pd.Index(got).get_indexer(ids)
 if meta.get('rows')!=len(got) or not got.is_unique or (ix<0).any() or raw.shape[0]!=len(got) or raw.ndim!=3:raise ValueError(f'cache contract {cache}')
 x=np.asarray(raw[ix],dtype=np.float32)
 if not np.isfinite(x).all():raise ValueError(f'nonfinite {cache}')
 return np.concatenate((x.mean(1),x.max(1),x.std(1,ddof=1)),1)
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);arg=a.parse_args();cfg=json.loads(arg.config.read_text());out=Path(cfg['output']);models=Path(cfg['models'])
 if (out/'results.json').exists() or models.exists():raise FileExistsError('fresh measured result/models required')
 mpath=Path(cfg['manifest']);m=json.loads(mpath.read_text());ids=sum((m['parts'][k]['ids'] for k in ('train','calibration','screen')),[])
 if [len(m['parts'][k]['ids']) for k in ('train','calibration','screen')]!=[1553,500,1021] or len(ids)!=len(set(ids)):raise ValueError('fixed split')
 lab=Path(cfg['labels']);y=pd.read_csv(lab,dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.int8)
 sig=pool(cfg['siglip_cache'],ids);dino=pool(cfg['dino_cache'],ids)
 qids=pd.read_csv(Path(cfg['qwen_cache'])/'ids.csv',dtype={'item_id':str}).item_id; qraw=np.load(Path(cfg['qwen_cache'])/'features.npy',mmap_mode='r',allow_pickle=False);qix=pd.Index(qids).get_indexer(ids)
 if not qids.is_unique or (qix<0).any() or qraw.shape!=(3074,3,1536):raise ValueError('qwen cache contract')
 q=np.asarray(qraw[qix],dtype=np.float32).reshape(3074,4608)
 z=np.load(cfg['geometry_package'],allow_pickle=False);g=np.asarray(z['g'],dtype=np.float32)
 if z['ids'].astype(str).tolist()!=ids or g.shape!=(3074,766) or not np.array_equal(z['y'].astype(np.int8),y):raise ValueError('geometry contract')
 common=np.concatenate((sig,dino,g),1); arms={'siglip_dino_geometry':common,'siglip_dino_geometry_qwen':np.concatenate((common,q),1)}
 if common.shape[1]!=13822 or arms['siglip_dino_geometry_qwen'].shape[1]!=18430:raise ValueError('unexpected direct pooled dimensions')
 out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True);records=[];saved={};start=time.monotonic()
 for seed in cfg['seeds']:
  for arm,x in arms.items():
   model=CatBoostClassifier(loss_function='MultiLogloss',iterations=600,depth=6,learning_rate=.05,l2_leaf_reg=10,border_count=64,rsm=float(cfg['catboost']['rsm']),random_seed=seed,thread_count=4,task_type='CPU',verbose=False,allow_writing_files=False)
   model.fit(x[:1553],y[:1553]);p=np.asarray(model.predict_proba(x[1553:]),dtype=np.float32)
   if p.shape!=(1521,11) or not np.isfinite(p).all():raise ValueError('model probabilities')
   alpha,rule,t,cm=optimize_quality_blend(y[1553:2053],p[:500]);binary=enforce_quality_consistency(p[500:],alpha,rule)>=t;met=competition_score(y[2053:],binary)
   path=models/f'{arm}_seed{seed}.cbm';model.save_model(path);key=f'{arm}_seed{seed}';saved[key]=p
   records.append({'seed':seed,'arm':arm,'input_dimensions':int(x.shape[1]),'screen_metrics':met,'calibration':{'method':'optimize_quality_blend','alpha':alpha,'rule':rule,'thresholds':t.tolist(),'metrics_reused_for_threshold_selection':cm},'model_sha256':digest(path)})
   np.savez_compressed(out/f'{key}.npz',calibration_ids=np.asarray(ids[1553:2053]),screen_ids=np.asarray(ids[2053:]),probabilities=p,alpha=alpha,rule=rule,thresholds=t)
   (out/'partial_results.json').write_text(json.dumps({'status':'running_or_interrupted','completed_arms':records,'seconds':time.monotonic()-start},indent=2)+'\n')
   print(json.dumps({'seed':seed,'arm':arm,'metrics':met}),flush=True)
 np.savez_compressed(out/'primary_predictions.npz',calibration_ids=np.asarray(ids[1553:2053]),screen_ids=np.asarray(ids[2053:]),calibration_y=y[1553:2053],screen_y=y[2053:],**saved)
 rec={(x['arm'],x['seed']):x for x in records};d={str(s):rec[('siglip_dino_geometry_qwen',s)]['screen_metrics']['score']-rec[('siglip_dino_geometry',s)]['screen_metrics']['score'] for s in cfg['seeds']}
 result={'protocol':'Fixed matched development screen. Unlabelled mean/max/sample-std pooling over frozen six-view SigLIP and DINO descriptors; no PCA or probability-level compression. CatBoost trains only 1553 rows; per-arm calibration-only optimize_quality_blend on 500 rows.','rows':{'train':1553,'calibration':500,'screen':1021},'records':records,'delta_qwen_minus_control':d,'mean_delta':float(np.mean(list(d.values()))),'seconds':time.monotonic()-start,'source_sha256':{'manifest':digest(mpath),'labels':digest(lab),'siglip_features':digest(Path(cfg['siglip_cache'])/'train.npy'),'siglip_ids':digest(Path(cfg['siglip_cache'])/'train_ids.csv'),'dino_features':digest(Path(cfg['dino_cache'])/'train.npy'),'dino_ids':digest(Path(cfg['dino_cache'])/'train_ids.csv'),'qwen_features':digest(Path(cfg['qwen_cache'])/'features.npy'),'qwen_ids':digest(Path(cfg['qwen_cache'])/'ids.csv'),'geometry_package':digest(cfg['geometry_package'])},'primary_predictions_sha256':digest(out/'primary_predictions.npz')}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'mean_delta':result['mean_delta'],'seconds':result['seconds']}),flush=True)
if __name__=='__main__':main()
