import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,resource
from pathlib import Path
import numpy as np
resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
item='2246ab44-0920-467a-b057-c8ac96b3a3db'
with np.load('data/AIC_data/train/'+item+'.npz',allow_pickle=False) as mesh:
 f=mesh['faces'];e=np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);order=np.lexsort((e[:,1],e[:,0]));e=e[order]
 starts=np.r_[0,np.flatnonzero(np.any(e[1:]!=e[:-1],axis=1))+1,len(e)];d=np.diff(starts);valid=e[starts[:-1],0]!=e[starts[:-1],1]
 r={'item_id':item,'faces':len(f),'raw_nonmanifold_squared_budget':int(np.sum(d[d>2].astype(np.int64)**2)),'valid_nonmanifold_squared_budget':int(np.sum(d[(d>2)&valid].astype(np.int64)**2)),'degenerate_edge_groups':int((~valid).sum()),'max_raw_degree':int(d.max()),'max_valid_degree':int(d[valid].max()),'largest_valid_degrees':sorted(d[valid].tolist(),reverse=True)[:10]}
 Path('reports/single19_topology_nonmanifold_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
