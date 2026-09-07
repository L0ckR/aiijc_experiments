"""Frozen full DGCNN surface features; deterministic CPU screening extractor."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dgcnn_encoder import DGCNNEncoder
from src.primitive_features import sample_surface
from src.paths import build_file_index,resolve_split_dir


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True)
    ap.add_argument('--random-control',action='store_true');ap.add_argument('--limit',type=int)
    args=ap.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError('Fresh output required')
    torch.set_num_threads(2);torch.manual_seed(42)
    model=DGCNNEncoder().eval()
    path=Path('data/pretrained/dgcnn/model.cls.1024.t7')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!='d663bda244ab0c40bc5585e540e2b406051f29200438d4dad3b0a108acc6f651':
        raise ValueError('Checkpoint checksum mismatch')
    if not args.random_control:
        state=torch.load(path,weights_only=True,map_location='cpu')
        model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
    manifest=json.loads(Path('reports/feature_screen_v1/manifest.json').read_text())
    ids=sum([manifest['parts'][p]['ids'] for p in ['train','calibration','screen']],[])[:args.limit]
    index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
    rows=[];start=time.monotonic()
    with torch.inference_mode():
        for item in ids:
            with np.load(index[item],allow_pickle=False) as mesh:
                p=sample_surface(mesh['vertices'],mesh['faces'])[:1024]
            p=p-p.mean(0);scale=np.linalg.norm(p,axis=1).max()
            if not np.isfinite(scale) or scale<1e-12:raise ValueError('Degenerate point cloud')
            x=torch.from_numpy((p/scale).astype(np.float32).T.copy())[None]
            rows.append(model.encode(x)[0].numpy().copy())
            if len(rows)%100==0:print('PROGRESS',len(rows),len(ids),time.monotonic()-start,flush=True)
    features=np.stack(rows)
    if not np.isfinite(features).all():raise ValueError('Nonfinite features')
    out.mkdir(parents=True)
    np.savez_compressed(out/'features.npz',ids=np.asarray(ids),features=features)
    (out/'complete.json').write_text(json.dumps({'rows':len(ids),'shape':list(features.shape),
        'seed':42,'random_control':args.random_control,'labels_used':False,'checkpoint_sha256':digest,
        'points':1024,'k':20,'sampling':'area, first1024/2048 samples; center and unit max radius',
        'seconds':time.monotonic()-start}))
    print('COMPLETE',features.shape,time.monotonic()-start,flush=True)


if __name__=='__main__':main()
