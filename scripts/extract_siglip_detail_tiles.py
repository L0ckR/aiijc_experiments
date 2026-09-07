"""Label-free fixed detail-crop SigLIP features appended to cached full views."""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from torchvision.transforms import InterpolationMode, v2
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import split_six_views
from src.foreground_crop import detail_quadrants
from src.paths import build_file_index,resolve_split_dir
from src.pretrained_policy import PINNED_REVISIONS,require_open_weights
from scripts.extract_dinov2_views import encode_view_chunks


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-cache',default='data/siglip2_so400m384')
    ap.add_argument('--output',required=True);ap.add_argument('--manifest',default='reports/feature_screen_v1/manifest.json')
    ap.add_argument('--batch-size',type=int,default=1);ap.add_argument('--ratio',type=float,default=.75)
    ap.add_argument('--zero-detail',action='store_true',help='Same-width architecture control with zero appended detail features')
    args=ap.parse_args();out=Path(args.output);base=Path(args.base_cache)
    if out.exists():raise FileExistsError('Fresh output required')
    if args.batch_size<1 or not 0<args.ratio<=1:raise ValueError('Invalid batching or crop ratio')
    config=json.loads((base/'config.json').read_text());backbone=config['backbone'];require_open_weights(backbone)
    if config.get('last_blocks',1)!=1:raise ValueError('This extractor accepts one-block base descriptors')
    manifest=json.loads(Path(args.manifest).read_text())
    ids=sum([manifest['parts'][p]['ids'] for p in ['train','calibration','screen']],[])
    base_ids=pd.read_csv(base/'train_ids.csv',dtype={'item_id':str}).item_id
    positions=pd.Index(base_ids).get_indexer(ids)
    base_raw=np.load(base/'train.npy',mmap_mode='r')
    if not base_ids.is_unique or (positions<0).any() or base_raw.shape[1:]!=(6,2304):
        raise ValueError('Expected complete 6x2304 SigLIP base cache')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');size=int(config['size']);revision=PINNED_REVISIONS.get(backbone)
    mean=config['mean'];std=config['std'];model=transform=index=None
    if not args.zero_detail:
        kwargs={'img_size':size}
        if revision:kwargs['pretrained_cfg_overlay']={'hf_hub_id':f'timm/{backbone}@{revision}'}
        model=timm.create_model(backbone,pretrained=True,num_classes=0,**kwargs).to(device).eval()
        transform=v2.Compose([v2.ToImage(),v2.Resize((size,size),interpolation=InterpolationMode.BICUBIC,antialias=True),
            v2.ToDtype(torch.float32,scale=True),v2.Normalize(mean,std)])
        index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.png')
    out.mkdir(parents=True);shape=(len(ids),6,4608)
    features=np.lib.format.open_memmap(out/'train.npy',mode='w+',dtype=np.float16,shape=shape);start=time.monotonic()
    for start_pos in range(0,len(ids),args.batch_size):
        end=min(len(ids),start_pos+args.batch_size);batch_ids=ids[start_pos:end]
        if args.zero_detail:
            detail=np.zeros((end-start_pos,6,base_raw.shape[-1]),dtype=np.float32)
        else:
            tiles=[]
            for item in batch_ids:
                with Image.open(index[item]) as sheet:
                    tiles.extend(tile.convert('RGB') for view in split_six_views(sheet) for tile in detail_quadrants(view,args.ratio))
            x=torch.stack([transform(tile) for tile in tiles]).to(device)
            with torch.amp.autocast('cuda',enabled=device.type=='cuda'):
                desc=encode_view_chunks(model,x,blocks=1,patch_pooling='mean',chunk_size=0)
            detail=desc.reshape(end-start_pos,6,4,-1).amax(2).float().cpu().numpy()
        features[start_pos:end]=np.concatenate([base_raw[positions[start_pos:end]],detail],axis=-1)
        if end%100==0 or end==len(ids):print('PROGRESS',end,len(ids),round(time.monotonic()-start,1),flush=True)
    features.flush();pd.DataFrame({'item_id':ids}).to_csv(out/'train_ids.csv',index=False)
    (out/'train_complete.json').write_text(json.dumps({'rows':len(ids),'shape':list(shape)}))
    (out/'config.json').write_text(json.dumps({'backbone':backbone,'weight_license':require_open_weights(backbone),
        'weight_revision':revision,'size':size,'mean':mean,'std':std,'last_blocks':1,'seed':42,
        'no_labels_used':True,'base_cache':str(base),'descriptor':'base full-view descriptor plus max of four fixed 75% detail crops per view',
        'crop_ratio':args.ratio,'detail_pool':'zero' if args.zero_detail else 'maximum'},indent=2))
    print('COMPLETE',shape,round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':main()
