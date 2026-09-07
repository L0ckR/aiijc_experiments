"""Resumable generation with exact file hashes for duplicate auditing."""
import argparse, hashlib, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.stat_features import mesh_statistics, render_statistics
from src.paths import resolve_data_root,resolve_split_dir,build_file_index


def one(record):
    item,mesh,image,cache=record
    target=Path(cache)/f'{item}.json'
    if target.exists(): return json.loads(target.read_text())
    row={'item_id':item}
    for kind,path in [('mesh',mesh),('image',image)]:
        with open(path,'rb') as stream:
            row[kind+'_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
    try:
        with np.load(mesh,allow_pickle=False) as data:
            row.update(mesh_statistics(data['vertices'],data['faces']))
    except Exception as exc:
        row['mesh_error']=type(exc).__name__
    try: row.update(render_statistics(image))
    except Exception as exc: row['render_error']=type(exc).__name__
    temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(row,allow_nan=False));temporary.replace(target)
    return row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data/AIC_data')
    ap.add_argument('--workers',type=int,default=6);ap.add_argument('--limit',type=int)
    ap.add_argument('--screen-manifest',help='Generate train/calibration/screen IDs only; never overwrite full feature tables')
    ap.add_argument('--cache-tag',default='stat_v1',help='Use a NEW tag when feature code changes to avoid stale per-object caches')
    args=ap.parse_args();root=resolve_data_root(args.data)
    if not args.cache_tag.replace('_','').isalnum():raise ValueError('Cache tag must be alphanumeric/underscore')
    wanted=None
    if args.screen_manifest:
        manifest=json.loads(Path(args.screen_manifest).read_text())
        wanted=[i for part in ['train','calibration','screen'] for i in manifest['parts'][part]['ids']]
        if len(wanted)!=len(set(wanted)):raise ValueError('Overlapping screening IDs')
        wanted=set(wanted)
    for split in (['train'] if wanted is not None else ['train','test']):
        directory=resolve_split_dir(root,split)
        meshes=build_file_index(directory,'.npz');images=build_file_index(directory,'.png')
        if meshes.keys()!=images.keys(): raise ValueError('PNG/NPZ ID mismatch')
        if wanted is not None and not wanted.issubset(meshes):raise ValueError('Unknown screening IDs')
        cache=root/f'{split}_{args.cache_tag}_cache';cache.mkdir(exist_ok=True)
        records=[(i,str(meshes[i]),str(images[i]),str(cache)) for i in sorted(meshes) if wanted is None or i in wanted][:args.limit]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows=list(tqdm(pool.map(one,records,chunksize=1),total=len(records),desc=split))
        name=f'{split}_{args.cache_tag}'+('_screen' if wanted is not None else '')+('_smoke' if args.limit else '')+'.csv'
        pd.DataFrame(rows).to_csv(root/name,index=False)
        print(name,len(rows),flush=True)


if __name__=='__main__':main()
