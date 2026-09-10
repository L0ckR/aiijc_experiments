import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scripts.screen_feature_ideas import mask_earlier_blocks
r=Path(__file__).parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
c=json.loads((r/'config.json').read_text())
for p,h in c['input_sha256'].items():assert sha(p)==h
m=Path('data/dinov2_lreg336_multilayer_screen');s=Path('data/dinov2_lreg336_screen')
a=np.load(m/'train.npy',mmap_mode='r');b=np.load(s/'train.npy',mmap_mode='r');ids=pd.read_csv(m/'train_ids.csv',dtype=str).item_id;sid=pd.read_csv(s/'train_ids.csv',dtype=str).item_id
assert ids.is_unique and sid.is_unique and set(ids)==set(sid) and len(ids)==3074
pos=pd.Index(sid).get_indexer(ids);maxabs=0.;ss=0.;n=0;different=0;chunks=np.zeros(8);nonzero=0
for start in range(0,3074,32):
 x=np.array(a[start:start+32],dtype=np.float32);y=np.array(b[pos[start:start+32]],dtype=np.float32);assert np.isfinite(x).all() and np.isfinite(y).all()
 masked=mask_earlier_blocks(x,4);expected=np.zeros_like(x);expected[...,3072:4096]=x[...,3072:4096];expected[...,7168:8192]=x[...,7168:8192];assert np.array_equal(masked,expected)
 final=np.concatenate([x[...,3072:4096],x[...,7168:8192]],axis=-1);delta=final-y;maxabs=max(maxabs,float(np.max(np.abs(delta))));ss+=float(np.square(delta.astype(float)).sum());n+=delta.size;different+=int(np.count_nonzero(delta));chunks+=np.linalg.norm(x.reshape(-1,8,1024),axis=-1).sum(0);nonzero+=int(np.count_nonzero(np.any(x!=0,axis=(1,2))))
result={'status':'completed','rows':3074,'nonzero_rows':nonzero,'mask_chunks':[3,7],'mask_exact':True,'final_single_maxabs':maxabs,'final_single_rms':(ss/n)**.5,'different_values':different,'total_values':n,'mean_l2_perchunk':(chunks/(3074*6)).tolist(),'source_sha256':sha(__file__),'config_sha256':sha(r/'config.json'),'labels_read':False,'fit':False}
(r/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
