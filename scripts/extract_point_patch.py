"""Fixed-screen local pretrained 3D stem descriptors; no full Mamba encoder."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.point_patch_encoder import PointPatchEncoder,mesh_groups,CHECKPOINT
from src.paths import build_file_index,resolve_split_dir


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True)
    ap.add_argument('--limit',type=int);ap.add_argument('--random-control',action='store_true')
    args=ap.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError('Fresh output required')
    torch.set_num_threads(2);torch.manual_seed(42)
    model=PointPatchEncoder()
    if not args.random_control:model.load_reviewed()
    model.eval();start=time.monotonic()
    manifest=json.loads(Path('reports/feature_screen_v1/manifest.json').read_text())
    ids=sum([manifest['parts'][s]['ids'] for s in ['train','calibration','screen']],[])[:args.limit]
    index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
    rows=[]
    with torch.inference_mode():
        for item in ids:
            with np.load(index[item],allow_pickle=False) as mesh:
                groups=mesh_groups(mesh['vertices'],mesh['faces'])
            x=model(torch.from_numpy(groups).unsqueeze(0))[0]
            rows.append(torch.cat([x.mean(0),x.amax(0),x.std(0)]).numpy())
            if len(rows)%100==0:print('PROGRESS',len(rows),len(ids),flush=True)
    x=np.stack(rows)
    if not np.isfinite(x).all():raise ValueError('Nonfinite descriptors')
    out.mkdir(parents=True);np.savez_compressed(out/'features.npz',ids=np.asarray(ids),features=x)
    (out/'complete.json').write_text(json.dumps({'rows':len(ids),'shape':list(x.shape),
        'seconds':time.monotonic()-start,'checkpoint':CHECKPOINT,'random_control':args.random_control,
        'descriptor':'local stem mean/max/std; no Mamba blocks','seed':42,'labels_used':False}))
    print('COMPLETE',x.shape,time.monotonic()-start,flush=True)


if __name__=='__main__':main()
