"""Fixed-screen, area-sampled analytical primitive descriptors."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.primitive_features import mesh_primitive_features,sample_surface
from src.shape_distributions import shape_distributions
from src.self_intersections import intersection_features
from src.paths import build_file_index,resolve_split_dir


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--limit',type=int)
    ap.add_argument('--descriptor',choices=['primitive','distribution','intersection'],default='primitive')
    args=ap.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError('Fresh output required')
    manifest=json.loads(Path('reports/feature_screen_v1/manifest.json').read_text())
    ids=sum([manifest['parts'][s]['ids'] for s in ['train','calibration','screen']],[])[:args.limit]
    index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
    rows=[];start=time.monotonic()
    for item in ids:
        with np.load(index[item],allow_pickle=False) as mesh:
            if args.descriptor=='primitive':rows.append(mesh_primitive_features(mesh['vertices'],mesh['faces']))
            elif args.descriptor=='distribution':rows.append(shape_distributions(sample_surface(mesh['vertices'],mesh['faces'])))
            else:rows.append(intersection_features(mesh['vertices'],mesh['faces']))
        if len(rows)%100==0:print('PROGRESS',len(rows),len(ids),flush=True)
    x=np.stack(rows)
    if not np.isfinite(x).all():raise ValueError('Nonfinite features')
    sampling = ('strict non-coplanar AABB crossing proxy: up to 2048 faces and 20000 candidate pairs'
                if args.descriptor == 'intersection'
                else '2048 area points, capped at 200k candidate faces')
    out.mkdir(parents=True);np.savez_compressed(out/'features.npz',ids=np.asarray(ids),features=x)
    (out/'complete.json').write_text(json.dumps({'rows':len(ids),'shape':list(x.shape),
        'labels_used':False,'seed':42,'seconds':time.monotonic()-start,
        'descriptor':args.descriptor,'sampling':sampling}))
    print('COMPLETE',x.shape,time.monotonic()-start,flush=True)


if __name__=='__main__':main()
