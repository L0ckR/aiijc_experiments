"""Label-free frozen DINOv2 features; preserve six views and full frame occupancy."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import timm
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2
from src.data import MultiViewDataset,IMAGENET_MEAN,IMAGENET_STD
from src.paths import build_file_index,resolve_split_dir
from scripts.train import loader
from src.foreground_crop import ForegroundCrop
from src.pretrained_policy import require_open_weights,PINNED_REVISIONS


def view_descriptor(model,tokens,patch_pooling='mean'):
    if tokens.ndim==4:
        if patch_pooling!='mean':raise ValueError('Spatial maps use fixed mean/max descriptor')
        return torch.cat([tokens.mean((2,3)),tokens.amax((2,3))],1)
    prefix=model.num_prefix_tokens
    pooled=tokens[:,0] if prefix else model.forward_head(tokens,pre_logits=True)
    patches=tokens[:,prefix:]
    if patch_pooling=='mean':local=patches.mean(1)
    elif patch_pooling=='std':local=patches.float().std(1,correction=0).to(tokens.dtype)
    elif patch_pooling=='max':local=patches.amax(1)
    else:raise ValueError('Unknown patch pooling')
    return torch.cat([pooled,local],1)


def intermediate_descriptor(model,images,blocks):
    layers=model.forward_intermediates(images,indices=blocks,return_prefix_tokens=True,
        norm=True,output_fmt='NLC',intermediates_only=True)
    if len(layers)!=blocks or any(prefix.shape[1]<1 for _,prefix in layers):
        raise ValueError('Intermediate descriptor requires CLS prefixes')
    return torch.cat([prefix[:,0] for _,prefix in layers]+[patches.mean(1) for patches,_ in layers],1)


def encode_view_chunks(model,images,blocks=1,patch_pooling='mean',chunk_size=0):
    if chunk_size<0:raise ValueError('View chunk size cannot be negative')
    chunks=images.split(chunk_size) if chunk_size else [images]
    return torch.cat([view_descriptor(model,model.forward_features(x),patch_pooling)
        if blocks==1 else intermediate_descriptor(model,x,blocks) for x in chunks],0)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data/AIC_data')
    ap.add_argument('--output',default='data/dinov2_b336');ap.add_argument('--size',type=int,default=336)
    ap.add_argument('--batch-size',type=int,default=2);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--backbone',default='vit_base_patch14_dinov2.lvd142m')
    ap.add_argument('--weight-dtype',choices=['float32','float16'],default='float32')
    ap.add_argument('--view-batch-size',type=int,default=0)
    ap.add_argument('--gpu-memory-fraction',type=float,default=1.)
    ap.add_argument('--last-blocks',type=int,default=1)
    ap.add_argument('--patch-pooling',choices=['mean','std','max'],default='mean')
    ap.add_argument('--screen-manifest')
    ap.add_argument('--foreground-crop',action='store_true')
    ap.add_argument('--normal-shading',action='store_true')
    ap.add_argument('--limit',type=int);args=ap.parse_args()
    weight_license=require_open_weights(args.backbone)
    if not 0<args.gpu_memory_fraction<=1:raise ValueError('GPU memory fraction must be in (0,1]')
    if args.view_batch_size<0:raise ValueError('View batch size must be nonnegative')
    if args.last_blocks!=1 and args.patch_pooling!='mean':
        raise ValueError('Non-mean patch pooling currently requires single layer')
    spatial=args.backbone.startswith(('samvit_','convnext_'))
    if spatial and (args.last_blocks!=1 or args.patch_pooling!='mean'):
        raise ValueError('Spatial encoders support single-layer mean/max extraction only')
    out=Path(args.output)
    if out.exists():raise FileExistsError('Use a fresh cache directory')
    out.mkdir(parents=True);root=Path(args.data)
    torch.manual_seed(42);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    # SAM checkpoint relative-position tables retain their native size;
    # forward dynamically interpolates them for the actual input resolution.
    model_kwargs={} if spatial else {'img_size':args.size}
    if args.weight_dtype=='float16' and device.type!='cuda':raise ValueError('Half-weight extraction requires CUDA')
    revision=PINNED_REVISIONS.get(args.backbone)
    if revision:model_kwargs['pretrained_cfg_overlay']={'hf_hub_id':f'timm/{args.backbone}@{revision}'}
    model=timm.create_model(args.backbone,pretrained=True,num_classes=0,**model_kwargs)
    if args.weight_dtype=='float16':model=model.half()
    model=model.to(device).eval()
    if not spatial and not 1<=args.last_blocks<=len(model.blocks):raise ValueError('Invalid last-blocks count')
    mean=model.pretrained_cfg.get('mean',IMAGENET_MEAN);std=model.pretrained_cfg.get('std',IMAGENET_STD)
    (out/'config.json').write_text(json.dumps({**vars(args),
        'weight_license':weight_license,
        'weight_revision':revision,
        'descriptor':('Spatial feature map channel mean followed by channel max' if spatial else
            f'All selected block CLS vectors followed by patch {args.patch_pooling}; single block permits pretrained pooling without CLS'),
        'mean':mean,'std':std,
        'weights_frozen':True,'no_labels_used':True,'seed':42},indent=2))
    wanted=None
    if args.screen_manifest:
        manifest=json.loads(Path(args.screen_manifest).read_text())
        wanted=[i for part in ['train','calibration','screen'] for i in manifest['parts'][part]['ids']]
        if len(set(wanted))!=len(wanted):raise ValueError('Overlapping screening IDs')
    for split in (['train'] if wanted is not None else ['train','test']):
        index=build_file_index(resolve_split_dir(root,split),'.png')
        if wanted is not None and not set(wanted).issubset(index):raise ValueError('Unknown screening IDs')
        ids=sorted(index if wanted is None else wanted)[:args.limit];frame=pd.DataFrame({'item_id':ids})
        dummy=pd.DataFrame({'item_id':ids,'unused_geometry':0.})
        ds=MultiViewDataset(frame,index,dummy,args.size,train=False)
        # Match the backbone's bicubic interpolation without center cropping objects.
        from src.normal_shading import NormalShading
        ds.transform=v2.Compose(([NormalShading()] if args.normal_shading else [])+([ForegroundCrop()] if args.foreground_crop else [])+[v2.ToImage(),v2.Resize((args.size,args.size),
            interpolation=InterpolationMode.BICUBIC,antialias=True),v2.ToDtype(torch.float32,scale=True),
            v2.Normalize(mean,std)])
        features=np.lib.format.open_memmap(out/f'{split}.npy',mode='w+',dtype=np.float16,
                                          shape=(len(ds),6,2*model.num_features*args.last_blocks))
        position=0
        for step,batch in enumerate(loader(ds,args.batch_size,args.workers)):
            images=batch['images'].to(device);b=images.shape[0]
            with torch.amp.autocast('cuda',enabled=device.type=='cuda'):
                desc=encode_view_chunks(model,images.flatten(0,1),args.last_blocks,args.patch_pooling,args.view_batch_size)
            if not torch.isfinite(desc).all():raise FloatingPointError('Nonfinite encoder descriptors')
            features[position:position+b]=desc.reshape(b,6,-1).float().cpu().numpy()
            position+=b
            if step%100==0:print(split,position,'/',len(ds),flush=True)
        features.flush();frame.to_csv(out/f'{split}_ids.csv',index=False)
        (out/f'{split}_complete.json').write_text(json.dumps({'rows':position,'shape':list(features.shape)}))
        print('COMPLETE',split,position,flush=True)
    if device.type=='cuda':print('PEAK_ALLOCATED_BYTES',torch.cuda.max_memory_allocated(),flush=True)


if __name__=='__main__':main()
