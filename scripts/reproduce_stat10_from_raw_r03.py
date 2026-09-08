"""Reproduce the measured stat10 submission from raw organizer files and weights.

Legacy feature definitions are deliberate: this is replay of saved models, not
the separate geometry-v2 experiment. Reference predictions never enter inference.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, hashlib, json, sys, time, shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import requests
import torch
from catboost import CatBoostClassifier
from torch.utils.data import DataLoader
from torchvision.transforms import v2, InterpolationMode
from src.config import TARGET_COLUMNS, SUBMISSION_COLUMNS
from src.data import MultiViewDataset, IMAGENET_MEAN, IMAGENET_STD
from src.dino_stat_net import DinoStatNet
from src.features import extract_mesh_features, extract_render_features
from src.stat_features import mesh_statistics, render_statistics
from src.topology import welded_topology
from src.tabular_pipeline import assemble, cleaned_geometry
from src.metrics import enforce_quality_consistency

def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def download(record):
    destination = Path('raw') / (record['id'] + record['suffix'])
    if destination.exists() and sha(destination) == record['sha256']:
        return
    for attempt in range(4):
        try:
            response = requests.get(record['url'], headers={'Range': f"bytes={record['offset']}-{record['offset']+record['size']-1}"}, timeout=(15, 180))
            if response.status_code != 206 or len(response.content) != record['size']:
                raise RuntimeError('range response contract')
            if hashlib.sha256(response.content).hexdigest() != record['sha256']:
                raise RuntimeError('raw content checksum')
            destination.write_bytes(response.content)
            return
        except (requests.RequestException, RuntimeError):
            if attempt == 3:
                raise RuntimeError('organizer raw download failed: ' + record['id']) from None

def feature_row(item):
    mesh, image = Path('raw')/(item+'.npz'), Path('raw')/(item+'.png')
    base = {'item_id': item, **extract_mesh_features(str(mesh)), **extract_render_features(str(image))}
    with np.load(mesh, allow_pickle=False) as data:
        topology = {'item_id': item, **welded_topology(data['vertices'], data['faces'])}
        stat = {'item_id': item, **mesh_statistics(data['vertices'], data['faces']), **render_statistics(str(image))}
    return base, topology, stat

def compare_frames(actual, reference):
    numeric = reference.select_dtypes(include=[np.number]).columns
    a = actual.loc[reference.index, numeric].to_numpy(float)
    b = reference[numeric].to_numpy(float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        raise ValueError('Feature missingness differs from reference')
    valid = np.isfinite(a) & np.isfinite(b)
    return {'allclose_1e8': bool(np.allclose(a,b,rtol=1e-8,atol=1e-8,equal_nan=True)),
            'max_abs': float(np.abs(a[valid]-b[valid]).max(initial=0)), 'columns': len(numeric)}

def resolve_normalization(cfg):
    """Exactly the full-refit producer's configured-or-ImageNet fallback."""
    mean, std = cfg.get('mean', IMAGENET_MEAN), cfg.get('std', IMAGENET_STD)
    if len(mean) != 3 or len(std) != 3 or not np.isfinite([*mean, *std]).all() or min(std) <= 0:
        raise ValueError('Invalid normalization contract')
    return list(mean), list(std)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    config=json.loads(Path(args.config).read_text());out=Path(config['output']);out.mkdir(exist_ok=True)
    if (out/'results.json').exists():raise FileExistsError('Completed replay is immutable')
    for file, expected in config['payload_sha256'].items():
        if sha(file)!=expected:raise ValueError('Payload hash mismatch: '+file)
    ids=pd.read_csv('test.csv',dtype=str).item_id.tolist()
    if len(ids)!=669 or len(set(ids))!=669:raise ValueError('Authoritative 669-ID contract')
    ids=sorted(ids);train_ids=json.loads(Path('train_ids.json').read_text());start=time.monotonic()
    if len(train_ids)!=8964 or len(set(train_ids))!=8964 or any(not isinstance(i,str) or not i for i in train_ids):raise ValueError('Canonical train ID contract')
    def stage(name,**extra):
        result={'stage':name,'seconds':time.monotonic()-start,**extra};(out/'status.json').write_text(json.dumps(result));print(json.dumps(result),flush=True)
    stage('verifying_prior_raw_and_fresh_features')
    records=json.loads(Path('raw_ranges.json').read_text())
    if {(r['id'],r['suffix']) for r in records}!={(i,s) for i in ids for s in ('.png','.npz')} or len(records)!=1338:raise ValueError('Range coverage')
    # The old runtime completed raw mesh extraction. This runtime resumes its
    # hash-pinned outputs; only raw PNGs are needed for image-model inference.
    evidence=Path(config['prior_evidence_root'])
    for file,digest in config['prior_evidence_sha256'].items():
        if sha(evidence/file)!=digest:raise ValueError('Prior execution evidence hash: '+file)
    prep=json.loads((evidence/'preparation_status.json').read_text())
    runtime=json.loads((evidence/'runtime_gate.json').read_text())
    lineage=json.loads((evidence/'lineage.json').read_text())
    import importlib.metadata as metadata
    actual={name:metadata.version(name) for name in runtime['pins']}
    if any(actual[name].split('+')[0]!=version for name,version in runtime['pins'].items()):raise ValueError('Replacement runtime versions differ from pinned prior runtime')
    (out/'runtime_gate_recovery.json').write_text(json.dumps({'status':'PASS','actual':actual,'pins':runtime['pins']},indent=2))
    if prep.get('stage')!='completed' or prep.get('raw_files')!=1338 or runtime.get('status')!='PASS':raise ValueError('Prior raw/runtime completion missing')
    if lineage['raw_ranges_sha256']!=sha('raw_ranges.json') or lineage['fresh_feature_sha256']!=config['fresh_feature_sha256']:raise ValueError('Prior feature lineage mismatch')
    Path('raw').mkdir(exist_ok=True)
    png_records=[record for record in records if record['suffix']=='.png']
    if len(png_records)!=669:raise ValueError('PNG coverage')
    stage('downloading_verified_png_only',prior_mesh_extraction=True)
    with ThreadPoolExecutor(4) as pool:
        for n,_ in enumerate(pool.map(download,png_records),1):
            if n%100==0:stage('downloading_verified_png_only',completed=n,total=669)
    expected_files={'feature_parity.json','test_features.csv','test_topology.csv','test_stat_v1.csv'}
    if set(config['fresh_feature_sha256'])!=expected_files:raise ValueError('Fresh feature pin coverage')
    prior=Path(config['prior_output'])
    for file,digest in config['fresh_feature_sha256'].items():
        if sha(prior/file)!=digest:raise ValueError('Prior fresh feature hash: '+file)
        if file!='feature_parity.json':
            shutil.copyfile(prior/file,out/file)
            if sha(out/file)!=digest:raise ValueError('Recovery copy checksum')
    prior_checks=json.loads((prior/'feature_parity.json').read_text())
    if not all(row['allclose_1e8'] for row in prior_checks.values()):raise ValueError('Prior raw-feature parity was not PASS')
    feature_checks={}
    for kind in ('features','topology','stat_v1'):
        frame=pd.read_csv(out/f'test_{kind}.csv',dtype={'item_id':str}).set_index('item_id')
        reference=pd.read_csv(f'reference/test_{kind}.csv',dtype={'item_id':str}).set_index('item_id')
        feature_checks[kind]=compare_frames(frame,reference)
    (out/'feature_parity.json').write_text(json.dumps(feature_checks,indent=2))
    if not all(row['allclose_1e8'] for row in feature_checks.values()):raise ValueError('Resumed feature parity gate failed')
    geometry=cleaned_geometry(assemble(out,'test')[0]).loc[ids]
    stage('stat_inference');columns=json.loads(Path('weights/stat/features.json').read_text())['columns']
    x=geometry[columns].replace([np.inf,-np.inf],np.nan).astype(float);stat=[]
    for target in TARGET_COLUMNS:
        model=CatBoostClassifier();model.load_model('weights/stat/'+target.removeprefix('OUTPUT:')+'.cbm');stat.append(model.predict_proba(x,thread_count=2)[:,1])
    predictions={'stat':np.stack(stat,1)};del model
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for image replay')
    torch.set_num_threads(2);torch.manual_seed(42);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    for name in ('dino','siglip'):
        stage(name+'_inference');cfg=json.loads(Path(f'weights/{name}/config.json').read_text());cols=cfg['stat_columns']
        g=geometry[cols].fillna(pd.Series(cfg['stat_median'],index=cols)).to_numpy(np.float32)
        g=np.clip((g-np.asarray(cfg['stat_mean'],dtype=np.float32))/np.asarray(cfg['stat_std'],dtype=np.float32),-10,10)
        ref=np.load(f'reference/{name}_geometry.npz',allow_pickle=False)
        if ref['ids'].astype(str).tolist()!=ids or not np.allclose(g,ref['geometry'],rtol=1e-6,atol=1e-6):raise ValueError(name+' geometry normalization parity')
        gf=pd.DataFrame(g,columns=cols);gf.insert(0,'item_id',ids)
        dataset=MultiViewDataset(pd.DataFrame({'item_id':ids}),{i:Path('raw')/(i+'.png') for i in ids},gf,cfg['size'],False)
        mean,std=resolve_normalization(cfg)
        if [mean,std]!=config['expected_normalization'][name]:raise ValueError('Pinned normalization mismatch: '+name)
        dataset.transform=v2.Compose([v2.ToImage(),v2.Resize((cfg['size'],cfg['size']),interpolation=InterpolationMode.BICUBIC,antialias=True),v2.ToDtype(torch.float32,scale=True),v2.Normalize(mean,std)])
        model=DinoStatNet(len(cols),cfg['size'],pretrained=False,backbone=cfg['backbone'],unfreeze_blocks=0)
        checkpoint=torch.load(f'weights/{name}/model.pt',map_location='cpu',weights_only=False)
        if not checkpoint['full_refit'] or checkpoint['smoke_only'] or len(checkpoint['train_ids'])!=8964 or set(checkpoint['train_ids'])!=set(train_ids):raise ValueError('Full refit checkpoint lineage')
        model.load_state_dict(checkpoint['model'],strict=True);del checkpoint;model=model.to('cuda').eval();pred=[]
        with torch.inference_mode():
            for n,batch in enumerate(DataLoader(dataset,batch_size=1,num_workers=2,pin_memory=True),1):
                pred.append(model(batch['images'].cuda(),batch['geometry'].cuda()).sigmoid().cpu().numpy())
                if n%100==0:stage(name+'_inference',completed=n,total=669)
        predictions[name]=np.concatenate(pred);del model;torch.cuda.empty_cache()
    probability_parity={}
    for name,probability in predictions.items():
        if probability.shape!=(669,11) or not np.isfinite(probability).all() or probability.min()<0 or probability.max()>1:raise ValueError('Invalid raw probability')
        frame=pd.DataFrame(probability,index=pd.Index(ids,name='item_id'),columns=['p_'+c for c in TARGET_COLUMNS]);frame.to_csv(out/f'{name}_probabilities.csv')
        ref=pd.read_csv(f'reference/{name}_probabilities.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,frame.columns].to_numpy()
        probability_parity[name]={'max_abs':float(np.abs(probability-ref).max()),'mean_abs':float(np.abs(probability-ref).mean())}
        # Historical exporter loaded these CSV decimals as float64 before mixing.
        predictions[name]=pd.read_csv(out/f'{name}_probabilities.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,frame.columns].to_numpy(dtype=np.float64)
    recipes=json.loads(Path('recipes.json').read_text());qsource=.5*predictions['siglip']+.5*predictions['dino'];dsource=.45*predictions['siglip']+.45*predictions['dino']+.1*predictions['stat']
    qr=recipes['quality'];dr=recipes['defects'];quality=(enforce_quality_consistency(qsource,qr['alpha'],qr['rule'])[:,10]>=qr['thresholds'][10]);defects=dsource[:,:10]>=np.asarray(dr['thresholds'][:10])
    binary=np.column_stack([defects,quality]).astype(np.int8);frame=pd.DataFrame(binary,columns=SUBMISSION_COLUMNS);frame.insert(0,'item_id',ids);frame.to_csv(out/'submission.csv',index=False)
    reference=pd.read_csv('reference/submission.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,SUBMISSION_COLUMNS].to_numpy()
    changed=int(np.count_nonzero(binary!=reference));result={'status':'completed','raw_test_objects':669,'feature_parity':feature_checks,'probability_parity':probability_parity,'changed_cells_vs_reference':changed,'submission_sha256':sha(out/'submission.csv'),'reference_sha256':sha('reference/submission.csv'),'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'seconds':time.monotonic()-start,'config_sha256':sha(args.config),'exact_binary_reproduction':changed==0,'leaderboard_score':None,'recovery_of':config['recovery_of'],'fresh_feature_sha256':config['fresh_feature_sha256'],'normalization':config['expected_normalization'],'mesh_features_recomputed_this_run':False,'raw_npz_in_current_runtime':False,'raw_png_in_current_runtime':669,'prior_evidence_sha256':config['prior_evidence_sha256'],'provenance_note':'Two-runtime replay: completed r01 raw mesh feature extraction plus r03 hash-verified feature reuse and fresh PNG/model inference.'}
    (out/'results.json').write_text(json.dumps(result,indent=2));stage('completed',changed_cells=changed)

if __name__=='__main__':main()
