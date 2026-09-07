"""Prepare all-row frozen descriptors, train-fitted geometry and exact PNG ranges."""
import argparse,hashlib,json,sys,tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble,cleaned_geometry
from src.paths import build_file_index,resolve_split_dir


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['siglip','dino'],required=True)
    args=ap.parse_args();variant=args.variant
    out=Path('outputs/full_refit')/variant
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    cache=Path('data/siglip2_so400m384' if variant=='siglip' else 'data/dinov2_b336')
    head=Path('models_siglip2_so400m_bce' if variant=='siglip' else 'models_dinov2_stat_bce')/'fold_0.pt'
    saved=torch.load(head,map_location='cpu',weights_only=False)
    config=json.loads((cache/'config.json').read_text())
    ids=pd.read_csv(cache/'train_ids.csv',dtype=str).item_id
    labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id')
    if not ids.is_unique or set(ids)!=set(labels.index) or len(ids)!=8964:raise ValueError('Incomplete training IDs')
    root=Path('data/AIC_data');testids=sorted(build_file_index(resolve_split_dir(root,'test'),'.png'))
    cols=saved['stat_columns']
    train=cleaned_geometry(assemble(root,'train')[0]).loc[ids,cols]
    test=cleaned_geometry(assemble(root,'test')[0]).loc[testids,cols]
    median=train.median().fillna(0);raw=train.fillna(median).to_numpy(np.float32)
    mean=raw.mean(0);std=raw.std(0).clip(1e-6)
    geometry=np.clip((raw-mean)/std,-10,10)
    testgeometry=np.clip((test.fillna(median).to_numpy(np.float32)-mean)/std,-10,10)
    x=np.load(cache/'train.npy',mmap_mode='r')
    meta=json.loads((cache/'train_complete.json').read_text())
    if list(x.shape)!=meta['shape'] or len(x)!=len(ids) or not np.isfinite(x).all():raise ValueError('Invalid frozen cache')
    np.savez_compressed(out/'training.npz',images=x,geometry=geometry,test_geometry=testgeometry,
        labels=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32),ids=ids.to_numpy(str),test_ids=np.asarray(testids))
    config.update(variant=variant,seed=42,head_epochs=3,head_schedule_epochs=40,
        fine_epochs=1 if variant=='siglip' else 3,fine_schedule_epochs=3,
        stat_columns=cols,stat_median=median.tolist(),stat_mean=mean.tolist(),stat_std=std.tolist(),
        training_rows=len(ids),test_rows=len(testids),unfreeze_blocks=4)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    wanted=set(ids)|set(testids);ranges=[]
    with tarfile.open('data/AIC_data.tar','r:') as tar:
        for member in tar:
            name=Path(member.name)
            if member.isfile() and name.suffix=='.png' and name.stem in wanted:
                stream=tar.extractfile(member)
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
                ranges.append({'id':name.stem,'offset':member.offset_data,'size':member.size,'sha256':digest})
    if len(ranges)!=len(wanted) or {r['id'] for r in ranges}!=wanted:raise ValueError('PNG archive coverage mismatch')
    (out/'png_ranges.json').write_text(json.dumps(ranges))
    chunks=[]
    with (out/'training.npz').open('rb') as stream:
        while chunk:=stream.read(4*1024*1024):
            name=f'training.part.{len(chunks):03d}';(out/name).write_bytes(chunk);chunks.append(name)
    (out/'chunks.json').write_text(json.dumps({'chunks':chunks,
        'sha256':hashlib.sha256((out/'training.npz').read_bytes()).hexdigest()}))
    print('PREPARED',variant,'chunks',len(chunks),'png_bytes',sum(r['size'] for r in ranges),flush=True)


if __name__=='__main__':main()
