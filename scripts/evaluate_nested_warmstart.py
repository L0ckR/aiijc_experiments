"""Read-only fold-1 baseline evaluation for the fixed nested warmstart."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='3'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,platform,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from scripts.compare_single_models import evaluate
from scripts.evaluate_image_candidate import calibration_splits
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output']);rp=out/'warmstart_baseline.json';csv=out/'warmstart_oof.csv'
 if rp.exists() or csv.exists():raise FileExistsError('fresh warmstart baseline outputs required')
 torch.set_num_threads(3);torch.set_num_interop_threads(1);st=time.monotonic();state=torch.load(c['head'],map_location='cpu',weights_only=False)
 need={'model','image_dim','geometry_dim','stat_columns','stat_median','stat_mean','stat_std','fold','seed','cache','head_type','no_geometry_layernorm'}
 if not need<=set(state) or state['fold']!=1 or state['cache']!='data/siglip2_so400m384' or state['head_type']!='attention':raise ValueError('unexpected warmstart checkpoint')
 ids=pd.read_csv(Path(state['cache'])/'train_ids.csv',dtype={'item_id':str}).item_id;folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id').loc[ids,'fold'].to_numpy();held=np.flatnonzero(folds==1)
 if len(held)!=2965:raise ValueError('exact fold1 required')
 labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');y=labels.loc[ids.iloc[held],TARGET_COLUMNS].to_numpy(np.float32)
 raw=np.load(Path(state['cache'])/'train.npy',mmap_mode='r');views=np.asarray(raw[held],np.float32)
 frame,_,_=__import__('src.tabular_pipeline',fromlist=['assemble']).assemble(Path('data/AIC_data'),'train');frame=__import__('src.tabular_pipeline',fromlist=['cleaned_geometry']).cleaned_geometry(frame).loc[ids,state['stat_columns']];g=frame.fillna(pd.Series(state['stat_median'],index=state['stat_columns'])).to_numpy(np.float32);g=np.clip((g-state['stat_mean'])/state['stat_std'],-10,10).astype(np.float32)
 model=FrozenViewHead(state['image_dim'],state['geometry_dim'],targets=11);model.load_state_dict(state['model']);model.eval();p=[]
 with torch.inference_mode():
  for ix in np.array_split(held,32):p.append(model(torch.from_numpy(np.asarray(raw[ix],np.float32)),torch.from_numpy(g[ix])).sigmoid().numpy())
 p=np.concatenate(p);pd.DataFrame(p,columns=['p_'+x for x in TARGET_COLUMNS]).assign(item_id=ids.iloc[held].to_numpy()).loc[:,['item_id']+['p_'+x for x in TARGET_COLUMNS]].to_csv(csv,index=False)
 ev,b=evaluate(y,p,calibration_splits(y));r={'status':'completed','rows':len(held),'fold':1,'metrics':ev,'calibration_source':'scripts.evaluate_image_candidate.calibration_splits: 3-way MultilabelStratifiedKFold shuffle random_state=2026 within held fold1','checkpoint':c['head'],'checkpoint_fixed_before_held_evaluation':True,'source_sha256':{str(x):sha(x) for x in [Path(a.config),Path(c['head']),Path(state['cache'])/'train.npy',Path(state['cache'])/'train_ids.csv',Path(c['labels']),Path(c['folds']),Path(__file__),Path('scripts/compare_single_models.py'),Path('scripts/evaluate_image_candidate.py'),Path('src/frozen_view_head.py')]},'cpu_threads':3,'gpu':False,'seconds':time.monotonic()-st,'note':'Contextual initial-model baseline only. Fold1 labels are used solely after the fixed warm-head checkpoint to evaluate probabilities and fit within-fold calibration; no model fitting or selection occurs.'};rp.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['metrics']['cross_calibrated']),flush=True)
if __name__=='__main__':main()
