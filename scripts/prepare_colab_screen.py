"""Export fixed screening tensors and minimal code, never the raw dataset."""
import json,sys,tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from src.config import TARGET_COLUMNS

out=Path('outputs/colab_context_screen');out.mkdir(parents=True,exist_ok=False)
m=json.loads(Path('reports/feature_screen_v1/manifest.json').read_text())
parts=[m['parts'][s]['ids'] for s in ['train','calibration','screen']];ids=sum(parts,[])
assert len(ids)==len(set(ids))
n,c=len(parts[0]),len(parts[1]);cache=Path('data/siglip2_so400m384')
ci=pd.read_csv(cache/'train_ids.csv',dtype={'item_id':str}).item_id
positions=pd.Index(ci).get_indexer(ids);assert (positions>=0).all()
complete=json.loads((cache/'train_complete.json').read_text())
raw=np.load(cache/'train.npy',mmap_mode='r');assert list(raw.shape)==complete['shape']
x=np.array(raw[positions],dtype=np.float16)
frame,_,_=assemble(Path('data/AIC_data'),'train');frame=cleaned_geometry(frame).loc[ids]
selected=json.loads(Path('models_stat_v1/selection.json').read_text())['columns']
cleaner=FeatureCleaner().fit(frame.iloc[:n][selected]);frame=cleaner.transform(frame)
median=frame.iloc[:n].median().fillna(0);g=frame.fillna(median).to_numpy(np.float32)
g=np.clip((g-g[:n].mean(0))/g[:n].std(0).clip(1e-6),-10,10)
y=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
assert np.isfinite(x).all() and np.isfinite(g).all()
np.savez_compressed(out/'screen.npz',x=x,g=g,y=y,n=n,c=c)
(out/'manifest.json').write_text(json.dumps(m,indent=2))
with tarfile.open(out/'code.tar.gz','w:gz') as t:
    for f in ['src/__init__.py','src/frozen_view_head.py','src/metrics.py','scripts/colab_context_screen.py']:
        t.add(f,arcname=f)
print(out, 'rows',len(ids),'features',g.shape[1],flush=True)
