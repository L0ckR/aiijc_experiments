"""Checkpoint-only inference with own-held reproducibility gate; no fitting."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import argparse,json,hashlib,time,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from src.dino_stat_net import DinoStatNet
from src.data import MultiViewDataset
from src.paths import build_file_index,resolve_split_dir
from src.tabular_pipeline import assemble,cleaned_geometry
from src.config import TARGET_COLUMNS
from scripts.finetune_dinov2 import cache_transform
from scripts.train import loader,infer,seed_everything

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def geometry_for(stat,ids,saved):
 values=cleaned_geometry(stat).loc[ids,saved['stat_columns']].replace([np.inf,-np.inf],np.nan).to_numpy(np.float32)
 values=np.where(np.isnan(values),saved['stat_median'],values).astype(np.float32);values=np.clip((values-saved['stat_mean'])/saved['stat_std'],-10,10)
 assert np.isfinite(values).all();frame=pd.DataFrame(values,columns=saved['stat_columns']);frame.insert(0,'item_id',np.asarray(ids));return frame

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();cfg=json.loads(Path(args.config).read_text());out=Path(cfg['output']);assert not (out/'results.json').exists()
 snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();free=int(snapshot.split(',')[1]);assert free>8192,'Insufficient free GPU memory'
 (out/'gpu_preflight.json').write_text(json.dumps({'nvidia_smi':snapshot,'minimum_free_mib':8192,'coordination':'Root confirmed no active Linux ML GPU jobs; desktop/Windows utilization may be nonzero. No other processes touched.'},indent=2)+'\n')
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.5);seed_everything(42);root=Path(cfg['data']);testids=pd.read_csv(cfg['test_ids'],usecols=['item_id']).item_id.to_numpy(str);assert len(set(testids))==len(testids)==669
 trainstat,_,_=assemble(root,'train');teststat,_,_=assemble(root,'test');trainindex=build_file_index(resolve_split_dir(root,'train'),'.png');testindex=build_file_index(resolve_split_dir(root,'test'),'.png');folds=pd.read_csv(cfg['folds']).set_index('item_id');cache=json.loads(Path(cfg['cache_config']).read_text());started=time.monotonic();records=[];predictions=[]
 for fold,checkpoint in zip([1,2],cfg['checkpoints']):
  seed_everything(42);saved=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True);assert saved['fold']==fold and saved['backbone']==cache['backbone'];assert saved['image_size']==cache['size']
  model=DinoStatNet(saved['geometry_dim'],image_size=saved['image_size'],pretrained=False,unfreeze_blocks=saved['unfreeze_blocks'],backbone=saved['backbone'],unfreeze_pool=saved.get('unfreeze_pool',False))
  if saved.get('no_geometry_layernorm',False):model.head.geometry[0]=torch.nn.Identity()
  model.load_state_dict(saved['model'],strict=True);model.requires_grad_(False);model.to('cuda').eval()
  old=pd.read_csv(Path(checkpoint).parent/f'oof_image_fold_{fold}.csv').set_index('item_id');sample=old.index[np.linspace(0,len(old)-1,8,dtype=int)];assert (folds.loc[sample,'fold']==fold).all()
  ds=MultiViewDataset(pd.DataFrame({'item_id':sample}),trainindex,geometry_for(trainstat,sample,saved),saved['image_size'],False);ds.transform=cache_transform(cache,normal_flip=False);p=infer(model,loader(ds,1,2,False),torch.device('cuda'));expected=old.loc[sample,['p_'+c for c in TARGET_COLUMNS]].to_numpy();error=float(np.abs(p-expected).max());assert error<=cfg['held_max_abs_tolerance'],f'Ownheld replay failed fold{fold}: {error}'
  check={'fold':fold,'checkpoint':checkpoint,'checkpoint_sha256':sha(checkpoint),'ownheld_ids':sample.tolist(),'ownheld_max_abs_error':error,'tolerance':cfg['held_max_abs_tolerance'],'preprocessing':'saved statcolumns/median/mean/std, cache_transform raw6views bicubic, batch1, noTTA, same autocast/TF32'};records.append(check);(out/'held_preflight.json').write_text(json.dumps(records,indent=2)+'\n');print('HELD_REPLAY',fold,error,flush=True)
  ds=MultiViewDataset(pd.DataFrame({'item_id':testids}),testindex,geometry_for(teststat,testids,saved),saved['image_size'],False);ds.transform=cache_transform(cache,normal_flip=False);p=infer(model,loader(ds,1,2,False),torch.device('cuda'));assert p.shape==(669,11) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();predictions.append(p)
  path=out/f'probabilities_fold{fold}.csv';pd.DataFrame(p,index=pd.Index(testids,name='item_id'),columns=['p_'+c for c in TARGET_COLUMNS]).to_csv(path);print('TEST_COMPLETE',fold,len(p),flush=True);del model,saved,ds;torch.cuda.empty_cache()
 mean=(predictions[0].astype(np.float64)+predictions[1].astype(np.float64))*.5;pd.DataFrame(mean,index=pd.Index(testids,name='item_id'),columns=['p_'+c for c in TARGET_COLUMNS]).to_csv(out/'probabilities_mean_fold12.csv')
 sources=cfg['checkpoints']+[cfg['cache_config'],cfg['folds'],cfg['test_ids'],args.config,__file__,'src/dino_stat_net.py','src/data.py','scripts/finetune_dinov2.py','data/AIC_data/train_features.csv','data/AIC_data/train_stat_v1.csv','data/AIC_data/test_features.csv','data/AIC_data/test_stat_v1.csv']
 result={'status':'completed','test_rows':669,'targets':TARGET_COLUMNS,'folds':[1,2],'averaging':'arithmetic mean raw fold1/fold2 probabilities; no calibration','held_preflight':records,'seconds':time.monotonic()-started,'gpu':torch.cuda.get_device_name(0),'gpu_peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'training':False,'siglip_modified':False,'source_sha256':{p:sha(p) for p in sources},'output_sha256':{p.name:sha(p) for p in out.glob('probabilities*.csv')}};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print('COMPLETE',result['seconds'],flush=True)
if __name__=='__main__':main()
