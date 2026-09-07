"""Fixed screening-only spatial features, never mutate source meshes."""
import argparse,json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.spatial_mesh_features import spatial_mesh_features
from src.paths import build_file_index,resolve_split_dir


def one(path):
    with np.load(path,allow_pickle=False) as data:
        return spatial_mesh_features(data['vertices'],data['faces'])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True)
    ap.add_argument('--limit',type=int);ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError('Fresh output required')
    start=time.monotonic()
    manifest=json.loads(Path('reports/feature_screen_v1/manifest.json').read_text())
    ids=sum([manifest['parts'][s]['ids'] for s in ['train','calibration','screen']],[])[:args.limit]
    if len(set(ids))!=len(ids):raise ValueError('Overlapping IDs')
    index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(one,[index[i] for i in ids],chunksize=1):
            rows.append(row)
            if len(rows)%100==0:print('PROGRESS',len(rows),len(ids),flush=True)
    x=np.stack(rows)
    if not np.isfinite(x).all():raise ValueError('Nonfinite spatial features')
    out.mkdir(parents=True)
    np.savez_compressed(out/'features.npz',ids=np.asarray(ids),features=x)
    (out/'complete.json').write_text(json.dumps({'rows':len(ids),'shape':list(x.shape),
        'seconds':time.monotonic()-start,'max_faces':200000,'seed':42,'labels_used':False}))
    print('COMPLETE',x.shape,flush=True)


if __name__=='__main__':main()
