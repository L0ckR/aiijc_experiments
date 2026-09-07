"""Offline guards and paired initialization checks; no experiment training."""
import tempfile,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from train import validate_cache,ConditionedHead,StandaloneHead
ids=np.array(['a','b'])
with tempfile.TemporaryDirectory() as td:
 p=Path(td)
 try:validate_cache(p,ids,'features.npy','ids.csv');raise AssertionError('missing sentinel accepted')
 except ValueError:pass
 (p/'complete.json').write_text(json.dumps({'rows':2}));pd.DataFrame({'item_id':['b','a']}).to_csv(p/'ids.csv',index=False);raw=np.ones((2,3,1536),np.float32);raw[0]*=2;np.save(p/'features.npy',raw)
 x,_=validate_cache(p,ids,'features.npy','ids.csv');assert x[0,0,0]==1 and x[1,0,0]==2
 raw[0]=0;np.save(p/'features.npy',raw)
 try:validate_cache(p,ids,'features.npy','ids.csv');raise AssertionError('zero partial row accepted')
 except ValueError:pass
 raw[0]=np.nan;np.save(p/'features.npy',raw)
 try:validate_cache(p,ids,'features.npy','ids.csv');raise AssertionError('NaN accepted')
 except ValueError:pass
for seed in [42,43]:
 torch.manual_seed(seed);a=ConditionedHead(32);torch.manual_seed(seed);b=ConditionedHead(32);assert all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters()))
 a.eval();b.eval();v=torch.randn(2,6,2304);g=torch.randn(2,32);f=torch.randn(2,3,1536)
 with torch.no_grad():
  assert a(v,g,f).shape==(2,11);assert torch.equal(a(v,g,f),b(v,g,f));assert not torch.equal(a(v,g,f),a(v,g,torch.zeros_like(f)))
  c=StandaloneHead(32).eval();assert torch.equal(c(v,g,f),c(torch.zeros_like(v),g,f))
print('PASS: missing/partial/nonfinite cache guards, ID reorder, paired initialization, conditioning, standalone excludes SigLIP.')
