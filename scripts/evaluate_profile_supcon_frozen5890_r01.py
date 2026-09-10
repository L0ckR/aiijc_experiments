"""Frozen four-checkpoint SupCon evaluation; no fitting or recalibration."""
from __future__ import annotations
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from src.profile_supcon_head import ProfileSupConHead
from src.block_calibration_v2 import apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency
from src.nested_seven_contract import ids_sha256
from src.tabular_pipeline import assemble, cleaned_geometry
from scripts.evaluate_dino_dense_depth_extended import transform_geometry

ARMS=("bce_two_forward","supcon_profile"); SEEDS=(42,43)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def read_ids(path):
    x=pd.read_csv(path,dtype={'item_id':str},usecols=['item_id'])['item_id'].astype(str).tolist()
    if not x or len(x)!=len(set(x)):raise ValueError('invalid IDs')
    return x
def labels(path,want):
    t=pd.read_csv(path,dtype={'item_id':str},usecols=['item_id',*TARGET_COLUMNS]).set_index('item_id')
    if t.index.duplicated().any() or set(want)-set(t.index):raise ValueError('label coverage')
    y=t.loc[want,TARGET_COLUMNS].to_numpy()
    if y.shape!=(len(want),11) or not np.isin(y,[0,1]).all():raise ValueError('nonbinary labels before cast')
    return y.astype(np.int8)
def views(cache,id_path,want,width):
    locations=pd.Index(read_ids(id_path)).get_indexer(want)
    if (locations<0).any():raise ValueError('cache ID coverage')
    x=np.asarray(np.load(cache,mmap_mode='r')[locations],dtype=np.float32)
    if x.shape!=(len(want),6,width) or not np.isfinite(x).all():raise ValueError('cache finite/shape')
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if (norm<=0).any():raise ValueError('cache norm')
    return x/norm
def verify_known_prefix(actual, expected):
    if actual.shape!=expected.shape or not np.array_equal(actual,expected):
        max_abs=float(np.abs(actual-expected).max()) if actual.shape==expected.shape else None
        raise AssertionError(f'known64 raw replay fails; maxabs={max_abs}')

def predict(model,v,g):
    model.eval(); chunks=[]
    with torch.inference_mode():
        for i in range(0,len(v),64):chunks.append(torch.sigmoid(model(v[i:i+64],g[i:i+64])).cpu().numpy())
    p=np.concatenate(chunks).astype(np.float32)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('probability range')
    return p
def measure(y,p,b,recipe):
    reconciled=enforce_quality_consistency(p,recipe['quality']['alpha'],recipe['quality']['rule'])
    return {'score':competition_score(y,b),'raw_ap':average_precision_score(y,p,average=None).tolist(),'reconciled_ap':average_precision_score(y,reconciled,average=None).tolist(),'f1':f1_score(y,b,average=None,zero_division=0).tolist(),'tp':((y==1)&(b==1)).sum(0).astype(int).tolist(),'fp':((y==0)&(b==1)).sum(0).astype(int).tolist(),'fn':((y==1)&(b==0)).sum(0).astype(int).tolist()}
def binary_diagnostic(y,b):
    return {'score':competition_score(y,b),'f1':f1_score(y,b,average=None,zero_division=0).tolist(),'tp':((y==1)&(b==1)).sum(0).astype(int).tolist(),'fp':((y==0)&(b==1)).sum(0).astype(int).tolist(),'fn':((y==1)&(b==0)).sum(0).astype(int).tolist()}
def required_inputs(cfg):
    return {'scripts/evaluate_profile_supcon_frozen5890_r01.py','src/profile_supcon_head.py','src/frozen_view_head.py','src/block_calibration_v2.py','src/calibration_thresholds.py','src/metrics.py','src/config.py','src/nested_seven_contract.py','src/tabular_pipeline.py','scripts/evaluate_dino_dense_depth_extended.py',cfg['manifest'],cfg['labels'],cfg['source_config'],cfg['source_predictions'],cfg['source_preprocessing'],cfg['source_recipes'],cfg['source_training_runs'],cfg['dino_cache'],cfg['dino_ids'],cfg['siglip_cache'],cfg['siglip_ids'],*(str(Path(cfg['data_root'])/f'train_{x}.csv') for x in ('features','topology','stat_v1')),*(str(Path(cfg['models'])/f'{a}_seed{s}.pt') for a in ARMS for s in SEEDS)}
def validate(cfg,path):
    if cfg['config_path']!=str(path) or cfg['seeds']!=list(SEEDS) or cfg['arms']!=list(ARMS) or cfg['threads']!=4 or cfg['interop_threads']!=1 or cfg['batch_size']!=64:raise ValueError('frozen evaluator contract')
    req=required_inputs(cfg)
    if set(cfg['input_sha256'])!=req:raise ValueError('exact required pin set')
    for p,h in cfg['input_sha256'].items():
        if sha(p)!=h:raise ValueError('input changed '+p)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args();cfg=json.loads(args.config.read_text());validate(cfg,args.config)
    out=Path(cfg['output'])
    if out.exists():raise FileExistsError('fresh output required')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    parts=json.loads(Path(cfg['manifest']).read_text())['parts']; train,cal,screen=[list(map(str,parts[k]['ids'])) for k in ('train','calibration','screen')]; known=train+cal+screen; replay=cal[:64]
    all_ids=read_ids(cfg['labels']); remaining=[x for x in all_ids if x not in set(known)]
    if [len(train),len(cal),len(screen)]!=[1553,500,1021] or len(all_ids)!=8964 or len(remaining)!=5890 or len(set(known+remaining))!=8964:raise ValueError('canonical partitions')
    ids=replay+remaining
    d=views(cfg['dino_cache'],cfg['dino_ids'],ids,1536); s=views(cfg['siglip_cache'],cfg['siglip_ids'],ids,2304); visual=torch.from_numpy((np.concatenate([d,s],-1)/np.sqrt(2.)).astype(np.float32))
    scaler=json.loads(Path(cfg['source_preprocessing']).read_text())
    if scaler['fit_ids_sha256']!=ids_sha256(train):raise ValueError('source geometry scaler fit identity')
    geom=torch.from_numpy(transform_geometry(cleaned_geometry(assemble(Path(cfg['data_root']),'train')[0]),ids,scaler))
    if not(torch.isfinite(visual).all() and torch.isfinite(geom).all()):raise ValueError('input finite')
    with np.load(cfg['source_predictions'],allow_pickle=False) as z:source={k:z[k].copy() for k in z.files}
    if source['item_id'].astype(str).tolist()!=cal+screen:raise ValueError('source calibration+screen ID order')
    recipes=json.loads(Path(cfg['source_recipes']).read_text()); recipe={(int(x['seed']),x['arm']):x['recipe'] for x in recipes}
    source_runs=json.loads(Path(cfg['source_training_runs']).read_text()); run_map={(int(x['seed']),x['arm']):x for x in source_runs}
    if set(run_map)!={(s,a) for s in SEEDS for a in ARMS} or any(x.get('updates')!=1000 for x in run_map.values()):raise ValueError('source four-fit update lineage')
    if set(recipe)!={(s,a) for s in SEEDS for a in ARMS}:raise ValueError('four fixed recipes')
    out.mkdir(parents=True); start=time.monotonic(); raw={'item_id':np.asarray(remaining,dtype='U36')}; binaries={'item_id':raw['item_id']}; records=[]
    for seed in SEEDS:
      for arm in ARMS:
        ck=Path(cfg['models'])/f'{arm}_seed{seed}.pt'; state=torch.load(ck,map_location='cpu',weights_only=False)
        if state.get('seed')!=seed or state.get('arm')!=arm or state.get('epochs')!=40 or state.get('training_ids')!=train or state.get('calibration_ids')!=cal or state.get('screen_ids')!=screen or state.get('config_sha256')!=cfg['source_config_sha256'] or state.get('updates')!=1000:raise ValueError('checkpoint lineage')
        if state.get('geometry_preprocessing')!=scaler:raise ValueError('checkpoint scaler lineage')
        model=ProfileSupConHead(width=256);model.load_state_dict(state['model'],strict=True); p=predict(model,visual,geom); expected=source[f'{arm}_seed{seed}_raw'][:64]
        verify_known_prefix(p[:64],expected)
        ext=p[64:];raw[f'{arm}_seed{seed}_raw']=ext;binary=apply_block_calibration_v2(ext,ext[:,:10],recipe[(seed,arm)]);binaries[f'{arm}_seed{seed}_binary']=binary
        records.append({'training_seed':seed,'arm':arm,'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'known64_replay_exact':True,'known64_replay_max_abs':0.0,'recipe':recipe[(seed,arm)]})
    rawp=out/'raw_all_four_before_labels.npz'; binp=out/'binaries_all_four_before_labels.npz';np.savez_compressed(rawp,**raw)
    # Fixed two-model diagnostic: control final quality, SupCon final defects, same training seed.
    # It has no raw/reconciled probability claim and is not a standalone 11-output model.
    splice={}
    for seed in SEEDS:
      diagnostic=np.column_stack([binaries[f'supcon_profile_seed{seed}_binary'][:,:10],binaries[f'bce_two_forward_seed{seed}_binary'][:,-1]]).astype(np.int8)
      key=f'bce_quality_supcon_defects_seed{seed}'; binaries[key]=diagnostic
      splice[key]={'definition':'BCE-two-forward final quality binary + SupCon-profile final ten defect binaries, same training seed','binary_sha256':hashlib.sha256(diagnostic.tobytes()).hexdigest()}
    np.savez_compressed(binp,**binaries);dump(out/'frozen_records_before_labels.json',records)
    manifest={'stage':'all four frozen raw/binaries and two diagnostic binaries before target labels','rows':5890,'ordered_ids_sha256':ids_sha256(remaining),'raw_sha256':sha(rawp),'binaries_sha256':sha(binp),'records':records,'two_model_diagnostics':splice,'config_sha256':sha(args.config)};dump(out/'prediction_complete_before_labels.json',manifest)
    # Only here can labels be opened for descriptive historical evaluation.
    y=labels(cfg['labels'],remaining); metrics={}; comparisons=[]
    for seed in SEEDS:
      for arm in ARMS:metrics[f'{arm}_seed{seed}']=measure(y,raw[f'{arm}_seed{seed}_raw'],binaries[f'{arm}_seed{seed}_binary'],recipe[(seed,arm)])
      a,b=metrics[f'supcon_profile_seed{seed}'],metrics[f'bce_two_forward_seed{seed}'];comparisons.append({'training_seed':seed,'comparison':'supcon_profile-bce_two_forward','score_delta':a['score']['score']-b['score']['score'],'quality_f1_delta':a['score']['quality_f1']-b['score']['quality_f1'],'weighted_defect_f1_delta':a['score']['artefacts_f1']-b['score']['artefacts_f1']})
    if sha(rawp)!=manifest['raw_sha256'] or sha(binp)!=manifest['binaries_sha256']:raise ValueError('prediction artifact changed after labels')
    payload=dict(raw);payload.update({k:v for k,v in binaries.items() if k!='item_id'});np.savez_compressed(out/'predictions.npz',**payload)
    dump(out/'results.json',{'status':'completed','rows':5890,'records':records,'metrics':metrics,'comparisons':comparisons,'fixed_bce_quality_supcon_defect_diagnostic':{k:{**v,'metrics':binary_diagnostic(y,binaries[k])} for k,v in splice.items()},'raw_sha256':sha(rawp),'binaries_sha256':sha(binp),'prediction_manifest_sha256':sha(out/'prediction_complete_before_labels.json'),'config_sha256':sha(args.config),'input_sha256':cfg['input_sha256'],'seconds':time.monotonic()-start,'limitations':['Historical/development remaining5890, not pristine confirmation.','No fit, recalibration, threshold/seed selection, blending, refit, test inference or submission.','BCE-quality/SupCon-defect splice is a fixed two-model diagnostic, not a standalone 11-output model.']})
if __name__=='__main__':main()
