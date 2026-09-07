"""Replay saved geometry transform without reading label arrays or fitting anything."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path.cwd()))
from src.tabular_pipeline import assemble,cleaned_geometry
p=Path(__file__).parent;c=json.loads((p/'config.json').read_text())
if (p/'results.json').exists():raise FileExistsError('Freshgate required')
a=np.load(c['package'],allow_pickle=False);ids=a['ids'];columns=a['geometry_columns'].tolist();selected=a['selected'].tolist();median=a['geometry_median'];mean=a['geometry_mean'];std=a['geometry_std'];old=a['g']
assert len(columns)==766 and len(set(columns))==766 and len(ids)==3074
frame,_,_=assemble(Path(c['raw_root']),'train');frame=cleaned_geometry(frame);allids=frame.index.to_numpy(str)
assert len(allids)==8964 and len(set(allids))==8964 and set(ids)<=set(allids)
frame=frame[columns].replace([np.inf,-np.inf],np.nan).astype(float);g=frame.fillna(pd.Series(median,index=columns)).to_numpy(np.float32);g=np.clip((g-mean)/std,-10,10);mask=np.asarray([x in selected for x in columns],np.float32);g*=mask;ix=pd.Index(allids).get_indexer(ids);exact=np.array_equal(g[ix],old);maxabs=float(np.max(np.abs(g[ix]-old)));assert np.isfinite(g).all();new=~np.isin(allids,ids)
r={'exact_replay':exact,'max_abs':maxabs,'known_rows':3074,'new_rows':int(new.sum()),'all_rows':8964,'shape':list(g.shape),'selected_mask_columns':int(mask.sum()),'labels_read':False,'fit_performed':False,'feature_order':columns,'source_sha256':{str(x):hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in [__file__,c['package'],'src/tabular_pipeline.py','src/stat_features.py',*[str(Path(c['raw_root'])/n) for n in ['train_features.csv','train_topology.csv','train_stat_v1.csv']]]}}
if not exact:raise ValueError('Savedtransformnotexactlyreproduced: '+str(maxabs))
assert new.sum()==5890
np.savez_compressed(p/'geometry_all.npz',item_id=allids,g=g,unseen_mask=new,geometry_columns=np.asarray(columns));r['artifact']='geometry_all.npz';(p/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ['source_sha256','feature_order']}))
