"""Reproduce bounded saved-error selection and mesh/image diagnostics. CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
OUT=Path(__file__).resolve().parent
SOURCE=Path('experiments/siglip/models/models_siglip2_metric_finetune_v1/oof_image_fold_0.csv')
ORACLE=Path('reports/single19_error_oracle_audit/fold0_cross_calibrated.npz')

def main():
 z=np.load(ORACLE,allow_pickle=False);p=pd.read_csv(SOURCE).set_index('item_id').loc[z['ids']]
 names=z['names'].tolist();labels=[c[2:] for c in p.columns];base=z['predictions'][names.index('siglip_metric')];y=z['y'];records=[]
 for label in ['quality','noisy','simple','set','open']:
  j=labels.index('OUTPUT:'+label)
  for tag,t in [('FP',0),('FN',1)]:
   candidates=np.flatnonzero((y[:,j]==t)&(base[:,j]!=t));order=candidates[np.argsort(p.iloc[candidates,j].values,kind='stable')];i=int(order[len(order)//2]);item=str(z['ids'][i]);mesh=Path('data/AIC_data/train')/(item+'.npz');png=mesh.with_suffix('.png')
   shapes={}
   with zipfile.ZipFile(mesh) as archive:
    for key in ['vertices','faces']:
     with archive.open(key+'.npy') as stream:
      version=np.lib.format.read_magic(stream);shape,_,dtype=(np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0)(stream);shapes[key]=list(shape)
   geometry={'shapes':shapes,'face_array_loaded':False,'vertex_extent':None,'vertex_loading_cap':500000}
   if shapes['vertices'][0]<=500000:
    with np.load(mesh,allow_pickle=False) as a:vertices=a['vertices']
    assert np.isfinite(vertices).all();extent=np.ptp(vertices,axis=0);geometry.update(vertex_extent=extent.tolist(),bbox_thinnest_longest_ratio=float(extent.min()/extent.max()))
   image=np.asarray(Image.open(png).convert('RGB'));height,width=image.shape[:2];assert height%2==0 and width%3==0
   views=[image[rr*height//2:(rr+1)*height//2,cc*width//3:(cc+1)*width//3] for rr in range(2) for cc in range(3)]
   fractions=[float(np.any(view<245,axis=-1).mean()) for view in views]
   records.append(dict(item_id=item,label=label,error=tag,stratum_count=len(candidates),raw_probability=float(p.iloc[i,j]),positive_labels=[s[7:] for s,a in zip(labels,y[i]) if a],image_path=str(png),image_sha256=hashlib.sha256(png.read_bytes()).hexdigest(),geometry=geometry,foreground_fraction=fractions,foreground_min_max_ratio=min(fractions)/max(fractions),viewed_by_assistant=True,other_models_correct_target=[name for mi,name in enumerate(names) if z['predictions'][mi,i,j]==y[i,j]]))
 result=dict(baseline='SigLIP metric fold0 single; not the newer full-OOF blend',rows=3003,selection='one median raw-target-probability item per FP/FN stratum of fixed crosscal decisions for quality/noisy/simple/set/open; deterministic, non-random and not representative prevalence',records=records,no_gpu=True,no_training=True,no_mesh_modification=True,no_label_changes=True,source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE,ORACLE,Path('data/AIC_data/train.csv'),Path(__file__)]})
 (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 for r in records:print(r['label'],r['error'],r['item_id'],r['geometry']['shapes']['faces'][0],round(r['foreground_min_max_ratio'],4),r['geometry'].get('bbox_thinnest_longest_ratio'))
if __name__=='__main__':main()
