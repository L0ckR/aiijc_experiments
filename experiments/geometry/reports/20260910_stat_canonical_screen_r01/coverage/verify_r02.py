import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=Path(__file__).parent;c=json.load(open(r/'verify_r02_config.json'))
for p,h in c['input_sha256'].items():
 if sha(p)!=h:raise ValueError(p)
y=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');f=pd.read_csv(c['features'],dtype={'item_id':str}).set_index('item_id');s=pd.read_csv(c['stat'],dtype={'item_id':str}).set_index('item_id');z=np.load(c['pred'],allow_pickle=False);ids=z['item_id'].astype(str)
for n,x in [('labels',y),('features',f),('stat',s)]:
 if len(x)!=8964 or not x.index.is_unique or set(x.index)!=set(ids):raise ValueError(n)
d=np.rint(np.expm1(f.loc[ids,'log_faces'].to_numpy(float))).astype('i8')>50000;actual=s.loc[ids,'tri_sampled'].to_numpy(float)==1
out={'rows':8964,'prediction_shape':list(z['stack7_binary'].shape),'id_alignment':bool(set(ids)==set(y.index)==set(f.index)==set(s.index)),'derived_vs_tri_sampled_mismatch_count':int((d!=actual).sum()),'derived_count':int(d.sum()),'actual_tri_sampled_count':int(actual.sum()),'source_sha256':{**c['input_sha256'],'runner':sha(__file__)}}
(r/'verification_r02_results.json').write_text(json.dumps(out,indent=2)+'\n')
