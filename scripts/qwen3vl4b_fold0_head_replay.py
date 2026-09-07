"""Frozen conditioned heads: known1521 parity before label-blind fold0 inference."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,hashlib,importlib.util
from pathlib import Path
import numpy as np,pandas as pd,torch

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cfg=json.loads(Path(a.config).read_text());out=Path(cfg['output']);torch.set_num_threads(2)
 if (out/'predictions.npz').exists():raise FileExistsError('No overwrite')
 for p,h in cfg['hashes'].items():assert sha(p)==h,p
 sp=importlib.util.spec_from_file_location('fixed_q3_head',cfg['head_source']);mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
 from src.metrics import enforce_quality_consistency
 known=np.load(cfg['package']);ids=known['ids'].astype(str);g=known['g'].astype(np.float32);assert g.shape==(3074,766)
 vi=pd.Index(pd.read_csv(Path(cfg['image_cache'])/'train_ids.csv').item_id);assert vi.is_unique
 allv=np.load(Path(cfg['image_cache'])/'train.npy',mmap_mode='r');pos=vi.get_indexer(ids);assert pos.min()>=0;v=np.array(allv[pos],np.float32)
 kc=Path(cfg['known_cache']);ki=pd.Index(pd.read_csv(kc/'ids.csv').item_id);assert ki.is_unique;ix=ki.get_indexer(ids);assert ix.min()>=0;raw=np.array(np.load(kc/'features.npy')[ix],np.float32)
 geo=np.load(cfg['geometry_all']);gi=pd.Index(geo['item_id'].astype(str));gp=gi.get_indexer(ids);assert gp.min()>=0 and np.array_equal(geo['g'][gp],g)
 saved={};gates=[];heads=[]
 def infer(model,views,geometry,features,parts):
  with torch.inference_mode():return np.concatenate([model(torch.from_numpy(views[ix]),torch.from_numpy(geometry[ix]),torch.from_numpy(features[ix])).sigmoid().numpy() for ix in parts])
 for seed in [42,43]:
  ck=torch.load(cfg['heads'][str(seed)],map_location='cpu',weights_only=False);assert np.array_equal(ck['feature_mean'],raw[:1553].mean(0));assert np.array_equal(ck['feature_std'],raw[:1553].std(0).clip(1e-5))
  sem=np.clip((raw-ck['feature_mean'])/ck['feature_std'],-8,8).astype(np.float32);model=mod.ConditionedHead(766,2560);model.load_state_dict(ck['model'],strict=True);model.eval();p=infer(model,v,g,sem,np.array_split(np.arange(1553,3074),25));old=np.load(cfg['known_predictions'][str(seed)]);assert np.array_equal(old['ids'],ids[1553:]);err=float(np.abs(p-old['probabilities']).max());assert err<=1e-6,err
  b=enforce_quality_consistency(p[500:],float(ck['alpha']),str(ck['rule']))>=ck['thresholds'];oldb=enforce_quality_consistency(old['probabilities'][500:],float(old['alpha']),str(old['rule']))>=old['thresholds'];assert np.array_equal(b,oldb)
  gates.append({'seed':seed,'known_raw_rows':1521,'raw_max_abs':err,'screen_binary_exact':True,'all3074_input_geometry_scaler_replay':True});heads.append((seed,model,ck))
 # All known-reference gates finish before any newfold inference.
 (out/'known_gate.json').write_text(json.dumps({'status':'PASS','gates':gates,'labels_read':False},indent=2)+'\n')
 cache=Path(cfg['fold0_cache']);meta=json.loads((cache/'complete.json').read_text());assert meta['rows']==3003 and meta['known16_max_abs_delta']==0
 newids=pd.read_csv(cache/'ids.csv').item_id.to_numpy();folds=pd.read_csv(cfg['folds']);expected=folds.loc[folds.fold==0,'item_id'].to_numpy();assert np.array_equal(newids,expected) and not set(newids)&set(ids)
 vg=vi.get_indexer(newids);gg=gi.get_indexer(newids);assert vg.min()>=0 and gg.min()>=0;nv=np.array(allv[vg],np.float32);ng=np.array(geo['g'][gg],np.float32);nr=np.array(np.load(cache/'features.npy'),np.float32);assert nr.shape==(3003,3,2560) and np.isfinite(nr).all()
 saved['item_id']=newids
 for seed,model,ck in heads:
  sem=np.clip((nr-ck['feature_mean'])/ck['feature_std'],-8,8).astype(np.float32);pred=infer(model,nv,ng,sem,np.array_split(np.arange(3003),50));saved[f'conditioned_p_{seed}']=pred;saved[f'conditioned_b_{seed}']=enforce_quality_consistency(pred,float(ck['alpha']),str(ck['rule']))>=ck['thresholds']
 np.savez_compressed(out/'predictions.npz',**saved)
 result={'status':'PASS','rows':3003,'gates':gates,'labels_read':False,'no_fitting':True,'source_sha256':sha(__file__),'config_sha256':sha(a.config),'predictions_sha256':sha(out/'predictions.npz')};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
