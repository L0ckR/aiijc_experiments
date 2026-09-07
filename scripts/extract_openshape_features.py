"""Frozen OpenShape PointBERT embeddings on the fixed label-free screen IDs."""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.openshape_features import prepare_openshape_points
from src.paths import build_file_index, resolve_split_dir
from src.pretrained_policy import PINNED_REVISIONS, require_open_weights

MODEL_NAME='OpenShape/openshape-pointbert-no-lvis'
CHECKSUM='b2063df60de050a039bba694920157ae6ce942991fe463ce76f5b89d95a2e0cb'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',required=True)
    ap.add_argument('--support-root',required=True,help='Pinned MIT OpenShape inference-support checkout')
    ap.add_argument('--limit',type=int)
    ap.add_argument('--batch-size',type=int,default=1)
    ap.add_argument('--points',type=int,default=10000)
    args=ap.parse_args()
    out=Path(args.output)
    if out.exists(): raise FileExistsError('Fresh output required')
    if args.points<512: raise ValueError('OpenShape validation requires at least 512 points')
    require_open_weights(MODEL_NAME)
    support=Path(args.support_root)
    if not (support/'openshape/__init__.py').is_file():
        raise FileNotFoundError('Expected openshape package under --support-root')
    sys.path.insert(0,str(support))
    import openshape
    path=Path('data/pretrained/openshape_no_lvis/model.pt')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=CHECKSUM: raise ValueError('Checkpoint checksum mismatch')
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=openshape.G14(state).eval().cuda()
    manifest=json.loads(Path('reports/feature_screen_v1/manifest.json').read_text())
    ids=sum([manifest['parts'][p]['ids'] for p in ['train','calibration','screen']],[])[:args.limit]
    index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
    rows=[]; start=time.monotonic(); batch=[]
    with torch.inference_mode():
        for pos,item in enumerate(ids,1):
            with np.load(index[item],allow_pickle=False) as mesh:
                batch.append(prepare_openshape_points(mesh['vertices'],mesh['faces'],args.points,seed=42))
            if len(batch)==args.batch_size or pos==len(ids):
                x=torch.from_numpy(np.stack(batch)).cuda(non_blocking=True)
                rows.extend(model(x).float().cpu().numpy())
                batch=[]
            if pos%100==0: print('PROGRESS',pos,len(ids),time.monotonic()-start,flush=True)
    features=np.asarray(rows,dtype=np.float32)
    if features.shape!=(len(ids),1280) or not np.isfinite(features).all():
        raise ValueError(f'Invalid embedding array: {features.shape}')
    out.mkdir(parents=True)
    np.savez_compressed(out/'features.npz',ids=np.asarray(ids),features=features)
    (out/'complete.json').write_text(json.dumps({
        'rows':len(ids),'shape':list(features.shape),'labels_used':False,'seed':42,
        'model':MODEL_NAME,'weight_license':require_open_weights(MODEL_NAME),
        'revision':PINNED_REVISIONS[MODEL_NAME],'checkpoint_sha256':digest,
        'support_root':str(support),'points':args.points,'neutral_rgb':[.4,.4,.4],
        'sampling':'area-uniform; centroid-centred; unit max radius; z-axis preserved',
        'seconds':time.monotonic()-start,
    }))
    print('COMPLETE',features.shape,time.monotonic()-start,flush=True)


if __name__=='__main__': main()
