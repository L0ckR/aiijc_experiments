import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from src.config import TARGET_COLUMNS
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=Path(__file__).parent;c=json.load(open(r/'config.json'));out=r/'results.json'
for p,h in c['input_sha256'].items():
 if sha(p)!=h:raise ValueError(p)
y=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');raw=y[TARGET_COLUMNS].apply(pd.to_numeric,errors='raise').to_numpy(float)
if not np.isin(raw,[0.,1.]).all():raise ValueError('nonbinary labels')
yv=raw.astype('i1');f=pd.read_csv(c['features'],dtype={'item_id':str}).set_index('item_id').loc[y.index];faces=np.rint(np.expm1(f.log_faces.to_numpy(float))).astype('i8');pred=np.load(c['predictions'],allow_pickle=False);ids=pred['item_id'].astype(str);pos={x:i for i,x in enumerate(ids)}
if set(ids)!=set(y.index):raise ValueError('ID mismatch')
b=pred['stack7_binary'][[pos[x] for x in y.index]];events={'quality_fp':((b[:,10]==1)&(yv[:,10]==0)),'quality_fn':((b[:,10]==0)&(yv[:,10]==1))}
for n in ('lowpoly','noisy','open'):
 j=TARGET_COLUMNS.index('OUTPUT:'+n);events[n+'_fp']=((b[:,j]==1)&(yv[:,j]==0));events[n+'_fn']=((b[:,j]==0)&(yv[:,j]==1))
res={'rows':len(y),'thresholds':{}}
for t in (50000,120000):
 m=faces>t;d={'count':int(m.sum()),'fraction':float(m.mean()),'labels':{},'errors':{}}
 for j,n in enumerate(TARGET_COLUMNS):d['labels'][n]={'positive_count':int(yv[:,j].sum()),'positive_cap_fraction':float(m[yv[:,j]==1].mean()),'negative_cap_fraction':float(m[yv[:,j]==0].mean())}
 for n,e in events.items():d['errors'][n]={'count':int(e.sum()),'cap_fraction':float(m[e].mean()) if e.any() else None}
 res['thresholds'][str(t)]=d
out.write_text(json.dumps(res,indent=2)+'\n')
