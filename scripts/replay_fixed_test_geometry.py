#!/usr/bin/env python3
"""Label-blind test g766 replay using saved train package transforms only."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from src.tabular_pipeline import assemble,cleaned_geometry
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);q=a.parse_args();c=json.loads(q.config.read_text());out=Path(c['output']);pkg=np.load(c['package'],allow_pickle=False);columns=pkg['geometry_columns'].tolist();median=pkg['geometry_median'];mean=pkg['geometry_mean'];std=pkg['geometry_std'];selected_names=set(map(str,pkg['selected'].tolist()));selected=np.asarray([name in selected_names for name in columns],dtype=np.float32)
 # Label-blind known train replay gate verifies the saved preprocessing before test use.
 train_frame,_,_=assemble(Path(c['raw_root']),'train');train_frame=cleaned_geometry(train_frame)[columns].replace([np.inf,-np.inf],np.nan).astype(float);train_ids=pkg['ids'].astype(str);train_raw=train_frame.fillna(pd.Series(median,index=columns)).to_numpy(np.float32);train_g=np.clip((train_raw-mean)/std,-10,10)*selected;train_pos=pd.Index(train_frame.index.astype(str)).get_indexer(train_ids)
 if (train_pos<0).any() or not np.array_equal(train_g[train_pos],pkg['g']):raise RuntimeError('known3074 exact replay gate failed')
 frame,_,_=assemble(Path(c['raw_root']),'test');frame=cleaned_geometry(frame);ids=frame.index.to_numpy(str);authoritative=pd.read_csv(c['test_csv'],dtype={'item_id':str}).item_id.to_numpy(str)
 if len(ids)!=669 or not np.array_equal(ids,authoritative):frame=frame.loc[authoritative];ids=authoritative
 if len(columns)!=766 or frame.index.has_duplicates or set(ids)!={p.stem for p in Path(c['mesh_root']).glob('*.npz')}:raise ValueError('test ID/geometry contract')
 raw=frame[columns].replace([np.inf,-np.inf],np.nan).astype(float).fillna(pd.Series(median,index=columns)).to_numpy(np.float32);g=np.clip((raw-mean)/std,-10,10)*selected
 if not np.isfinite(g).all() or g.shape!=(669,766):raise ValueError('invalid test g766')
 out.mkdir(parents=True,exist_ok=False);np.savez_compressed(out/'test_geometry_g766.npz',item_id=ids,g=g.astype(np.float32),geometry_columns=np.asarray(columns));(out/'complete.json').write_text(json.dumps({'rows':669,'shape':[669,766],'labels_read':False,'fit_performed':False,'package_transform_reused':True,'known3074_exact_replay':True,'source_sha256':{'runner':sha(__file__),'package':sha(c['package']),'test_csv':sha(c['test_csv']),'tabular_pipeline':sha('src/tabular_pipeline.py'),'stat_features':sha('src/stat_features.py'),**{name:sha(Path(c['raw_root'])/name) for name in ('train_features.csv','train_topology.csv','train_stat_v1.csv','test_features.csv','test_topology.csv','test_stat_v1.csv')}}},indent=2)+'\n')
if __name__=='__main__':main()
