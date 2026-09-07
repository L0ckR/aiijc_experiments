#!/usr/bin/env python3
"""Resumable label-free v2 global-area mesh-statistics cache builder."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.stat_features_v2 import mesh_statistics_v2


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schema():
    vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    faces=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
    return tuple(mesh_statistics_v2(vertices,faces,seed=42).keys())


def one(args):
    item, mesh, cache, names, seed = args
    target=Path(cache)/(item+'.npz')
    if target.exists():
        z=np.load(target,allow_pickle=False)
        if z['item_id'].item()==item and tuple(z['feature_names'].tolist())==tuple(names):
            return item, z['features']
    with np.load(mesh,allow_pickle=False) as z:
        values=mesh_statistics_v2(z['vertices'],z['faces'],seed=seed)
    row=np.array([values.get(name,np.nan) for name in names],dtype=np.float64)
    if not np.isfinite(row).all():
        raise FloatingPointError(f'nonfinite feature for {item}')
    tmp=target.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,item_id=np.asarray(item),feature_names=np.asarray(names),features=row,
                        mesh_sha256=np.asarray(sha(mesh)))
    os.replace(tmp,target)
    return item,row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text())
    out=Path(c['output']);cache=Path(c['cache_dir']);out.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists() or (out/'features.npz').exists(): raise FileExistsError('completed output exists')
    for path,expected in c['input_sha256'].items():
        if sha(path)!=expected:raise ValueError('source hash mismatch '+path)
    m=json.loads(Path(c['manifest']).read_text());all_ids=[i for part in ('train','calibration','screen') for i in m['parts'][part]['ids']]
    if [len(m['parts'][p]['ids']) for p in ('train','calibration','screen')]!=[1553,500,1021] or len(all_ids)!=len(set(all_ids)):raise ValueError('manifest contract')
    ids=c.get('sample_ids') or all_ids
    if len(ids)!=len(set(ids)) or not set(ids).issubset(all_ids):raise ValueError('sample IDs')
    root=Path(c['mesh_root']);paths={p.stem:p for p in root.glob('*.npz')}
    if not set(ids).issubset(paths):raise ValueError('missing mesh IDs')
    names=schema();started=time.monotonic();rows=[]
    records=[(item,str(paths[item]),str(cache),names,int(c['seed'])) for item in ids]
    with ProcessPoolExecutor(max_workers=int(c['workers'])) as pool:
        for n,(item,row) in enumerate(pool.map(one,records,chunksize=1),1):
            rows.append(row)
            if n%16==0 or n==len(records):
                (out/'progress.json').write_text(json.dumps({'status':'running','done':n,'total':len(records),'seconds':time.monotonic()-started},indent=2)+'\n')
    x=np.vstack(rows);assert x.shape==(len(ids),len(names)) and np.isfinite(x).all()
    np.savez_compressed(out/'features.npz',item_id=np.asarray(ids),features=x,feature_names=np.asarray(names),
                        seed=np.asarray(int(c['seed'])),schema_version=np.asarray('stat_global_area_v2'))
    (out/'complete.json').write_text(json.dumps({'status':'completed','rows':len(ids),'columns':len(names),'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'features_sha256':sha(out/'features.npz'),'source_sha256':{**{p:sha(p) for p in c['input_sha256']},'runner':sha(__file__),'config':sha(a.config)},'seconds':time.monotonic()-started,'labels_read':False},indent=2)+'\n')
if __name__=='__main__':main()
