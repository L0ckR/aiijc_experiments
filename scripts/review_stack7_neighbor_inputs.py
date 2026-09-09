import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from PIL import Image
from src.data import split_six_views,build_transform
from scripts.finetune_dinov2_v2 import cache_transform

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);c=json.loads(Path(ap.parse_args().config).read_text())
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 torch.set_num_threads(2);views=[split_six_views(Image.open(p).convert('RGB')) for p in c['images']];rows=[]
 for name,size,cfg in [('conv224',224,None),('conv320',320,None),('siglip384',384,c['siglip_config']),('dino336',336,c['dino_config'])]:
  transform=build_transform(size,False) if cfg is None else cache_transform(json.loads(Path(cfg).read_text()))
  a,b=[torch.stack([transform(v) for v in vs]) for vs in views];d=(a-b).abs();rows.append({'recipe':name,'shape':list(a.shape),'exact_equal':bool(torch.equal(a,b)),'mae_normalized_tensor':float(d.mean()),'maxabs_normalized_tensor':float(d.max()),'unequal_elements':int((d!=0).sum()),'total_elements':d.numel(),'per_view_mae':d.mean((1,2,3)).tolist()})
 g=pd.read_csv(c['geometry']).set_index('item_id').loc[c['ids']];a,b=g.to_numpy(float);finite=np.isfinite(a)&np.isfinite(b);diff=np.abs(a-b);rel=diff/np.maximum(np.maximum(np.abs(a),np.abs(b)),1e-12);order=np.argsort(-np.where(finite,rel,-1));geo={'columns':len(g.columns),'finite_pairs':int(finite.sum()),'exact_equal_finite_columns':int(((a==b)&finite).sum()),'unequal_columns':int(((a!=b)&finite).sum()),'largest_symmetric_relative_differences':[{'column':str(g.columns[i]),'a':float(a[i]),'b':float(b[i]),'absolute_difference':float(diff[i]),'relative_to_maxabs':float(rel[i])} for i in order[:12] if finite[i]],'no_scaler_fitted':True}
 Path(c['output']).write_text(json.dumps({'resized_inputs':rows,'raw_geometry':geo,'input_sha256':c['input_sha256']},indent=2)+'\n')
