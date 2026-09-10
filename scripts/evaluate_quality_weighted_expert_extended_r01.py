"""Frozen extended replay of all six CPU quality weighting heads; no fitting or recalibration."""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from scripts.train_quality_weighted_expert_r02 import select_cache, sha, visual_and_neighbors, quality_stats
from src.tabular_pipeline import assemble, cleaned_geometry

ARMS=('uniform','good_x2','rare_good')

def load_quality_records(path: str | Path) -> dict[tuple[int,str], dict]:
    data=json.loads(Path(path).read_text())
    if data.get('status')!='completed' or data.get('fits')!=6: raise ValueError('quality source incomplete')
    rows={(int(r['seed']),r['arm']):r for r in data['records']}
    if set(rows)!={(seed,arm) for seed in (42,43) for arm in ARMS}: raise ValueError('quality source records')
    return rows

def predict(model, views, geometry):
    model.eval(); values=[]
    with torch.inference_mode():
        for start in range(0,len(views),64):
            values.append(torch.sigmoid(model(torch.from_numpy(views[start:start+64]),torch.from_numpy(geometry[start:start+64]))).cpu().numpy().reshape(-1))
    out=np.concatenate(values)
    if not np.isfinite(out).all() or np.any((out<0)|(out>1)): raise ValueError('quality probability range')
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args();cfg=json.loads(args.config.read_text())
    if cfg['seeds'] != [42,43] or cfg['arms'] != list(ARMS) or cfg['threads'] != 4 or cfg['known_replay_tolerance'] != 1e-6: raise ValueError('fixed six-head contract')
    required={cfg[k] for k in ['manifest','labels','dino_cache','dino_ids','siglip_cache','siglip_ids','geometry_preprocessing','quality_results','quality_predictions','extended_results','depth4_seed42','depth4_seed43']}
    required.update(['scripts/evaluate_quality_weighted_expert_extended_r01.py','scripts/train_quality_weighted_expert_r02.py','scripts/evaluate_dino_dense_depth_extended.py','src/frozen_view_head.py','src/tabular_pipeline.py','src/config.py','src/metrics.py',*[str(Path(cfg['models'])/f'{arm}_seed{seed}.pt') for seed in cfg['seeds'] for arm in cfg['arms']],*[str(Path(cfg['data_root'])/f'train_{x}.csv') for x in ['features','topology','stat_v1']]])
    if not required.issubset(cfg['input_sha256']): raise ValueError('missing input pins')
    for p,h in cfg['input_sha256'].items():
        if sha(p)!=h: raise ValueError('changed pin: '+p)
    torch.set_num_threads(4)
    out=Path(cfg['output'])
    if out.exists(): raise FileExistsError('fresh output required')
    parts=json.loads(Path(cfg['manifest']).read_text())['parts']; known=sum((parts[k]['ids'] for k in ('train','calibration','screen')),[]);screen_ids=parts['screen']['ids']; replay_ids=screen_ids[:16]
    if len(known)!=3074 or len(set(known))!=3074: raise ValueError('known manifest')
    # Extended depth4 prediction defines the canonical unseen complement and supplies frozen defect bins.
    source={}
    for seed in cfg['seeds']:
        with np.load(cfg[f'depth4_seed{seed}'],allow_pickle=False) as z:
            source[seed]={key:z[key].copy() for key in z.files}
        if seed != cfg['seeds'][0] and source[seed]['item_id'].astype(str).tolist() != source[cfg['seeds'][0]]['item_id'].astype(str).tolist():
            raise ValueError('depth4 seed ID mismatch')
    extended_ids=source[42]['item_id'].astype(str).tolist()
    if len(extended_ids)!=5890 or len(set(extended_ids))!=5890 or set(extended_ids)&set(known): raise ValueError('extended complement')
    all_ids=replay_ids+extended_ids
    dino=select_cache(cfg['dino_cache'],cfg['dino_ids'],all_ids,1536);siglip=select_cache(cfg['siglip_cache'],cfg['siglip_ids'],all_ids,2304)
    views,_=visual_and_neighbors(dino,siglip,16) # neighbors unused; helper fixes exact per-view/equal concat construction.
    frame=cleaned_geometry(assemble(Path(cfg['data_root']),'train')[0]);scaler=json.loads(Path(cfg['geometry_preprocessing']).read_text());geometry=transform_geometry(frame,all_ids,scaler)
    source_records=load_quality_records(cfg['quality_results'])
    with np.load(cfg['quality_predictions'],allow_pickle=False) as z:
        prior={key:z[key].copy() for key in z.files}
    if prior['screen_ids'].astype(str).tolist()!=screen_ids: raise ValueError('quality screen ID lineage')
    out.mkdir(parents=True); raw={'item_id':np.asarray(extended_ids,dtype='U')}; frozen=[];start=time.monotonic()
    for seed in cfg['seeds']:
        src=source[seed]
        if src['prediction'].shape!=(5890,11) or not np.isin(src['prediction'],[0,1]).all(): raise ValueError('depth4 binary schema')
        for arm in cfg['arms']:
            row=source_records[(seed,arm)]; ck=Path(row['checkpoint'])
            if sha(ck)!=row['checkpoint_sha256']: raise ValueError('checkpoint hash')
            state=torch.load(ck,map_location='cpu',weights_only=False)
            if (state['seed'],state['arm'],state['image_dim'],state['geometry_dim'],state['targets'],state['width'],state['epochs']) != (seed,arm,3840,766,1,128,8): raise ValueError('checkpoint contract')
            model=FrozenViewHead(3840,766,targets=1,width=128);model.load_state_dict(state['model'],strict=True)
            known_p=predict(model,views[:16],geometry[:16]);screen_loc=np.asarray([screen_ids.index(item) for item in replay_ids])
            expected=prior[f'{arm}_seed{seed}_p_screen'][screen_loc]
            err=float(np.abs(known_p-expected).max())
            if err > cfg['known_replay_tolerance']: raise AssertionError(f'known16 replay exceeds tolerance {seed} {arm}: {err}')
            p=predict(model,views[16:],geometry[16:])
            threshold=float(row['threshold_recipe']['threshold']);b=(p>=threshold).astype(np.uint8)
            splice=src['prediction'].astype(np.uint8).copy();splice[:,-1]=b
            if not np.array_equal(splice[:,:10],src['prediction'][:,:10]): raise AssertionError('defect exactness')
            raw[f'{arm}_seed{seed}_p']=p;raw[f'{arm}_seed{seed}_b']=b;raw[f'{arm}_seed{seed}_spliced_b']=splice
            frozen.append({'seed':seed,'arm':arm,'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'known16_replay_max_abs':err,'threshold':threshold,'ten_defects_exact':True})
    np.savez_compressed(out/'raw_predictions_before_extended_labels.npz',**raw)
    # Raw frozen first. Labels now enter only for descriptive historical extended evaluation.
    labels=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id')
    y=labels.loc[extended_ids,TARGET_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isin(y,[0.,1.]).all():raise ValueError('extended binary labels')
    y=y.astype(np.int8); results=[]
    for seed in cfg['seeds']:
        base=source[seed]['prediction'].astype(np.uint8); base_score=competition_score(y,base)
        uniform_score=None
        for arm in cfg['arms']:
            p=raw[f'{arm}_seed{seed}_p'];b=raw[f'{arm}_seed{seed}_b'];splice=raw[f'{arm}_seed{seed}_spliced_b'];q=quality_stats(y[:,-1],p,float(source_records[(seed,arm)]['threshold_recipe']['threshold']))
            score=competition_score(y,splice)
            if arm=='uniform':uniform_score=score
            results.append({'seed':seed,'arm':arm,'quality':q,'spliced_score':score,'delta_vs_depth4':{k:float(score[k]-base_score[k]) for k in base_score},'quality_binary_exact_to_splice':bool(np.array_equal(b,splice[:,-1])),'ten_defects_exact':bool(np.array_equal(splice[:,:10],base[:,:10]))})
        for row in results:
            if row['seed']==seed: row['delta_vs_uniform_splice']={k:float(row['spliced_score'][k]-uniform_score[k]) for k in uniform_score}
    result={'status':'completed','rows':5890,'records':results,'frozen_replay':frozen,'raw_predictions_sha256':sha(out/'raw_predictions_before_extended_labels.npz'),'config_sha256':sha(args.config),'input_sha256':cfg['input_sha256'],'seconds':time.monotonic()-start,'protocol':'Frozen six-head extended evaluation: saved thresholds, no fit or calibration. First16 screen replay is fail-closed at max_abs <=1e-6 before 5890 raw predictions. Each splice preserves saved depth4 ten defect binaries exactly.','limitations':['These 5890 labels have project history and are not pristine independent validation.','All six arms are reported regardless of screen results; weighted versus uniform is descriptive and no selection/export follows.','Depth4 is an external defect control; uniform is the matched same-architecture weighting control.']}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
