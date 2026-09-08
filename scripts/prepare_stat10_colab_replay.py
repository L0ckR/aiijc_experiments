"""Create a checksum-pinned, test-only replay package without credentials."""
import argparse, hashlib, json, shutil, sys, tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False);payload=out/'payload';payload.mkdir()
    def copy(source,target):
        dest=payload/target;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    copy('data/test.csv','test.csv');ids=set(pd.read_csv('data/test.csv',dtype=str).item_id);assert len(ids)==669
    train_ids=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).item_id.tolist();assert len(train_ids)==len(set(train_ids))==8964
    (payload/'train_ids.json').write_text(json.dumps(train_ids))
    records=[];url='https://rndml-team-xr.obs.ru-moscow-1.hc.sbercloud.ru/mazurov/AIC_data.tar'
    with tarfile.open('data/AIC_data.tar','r:') as tar:
        for m in tar:
            p=Path(m.name)
            if m.isfile() and p.stem in ids and p.suffix in ('.npz','.png'):
                records.append(dict(id=p.stem,suffix=p.suffix,offset=m.offset_data,size=m.size,sha256=hashlib.file_digest(tar.extractfile(m),'sha256').hexdigest(),url=url))
    assert len(records)==1338; (payload/'raw_ranges.json').write_text(json.dumps(records,indent=2))
    for file in ['data','dino_stat_net','frozen_view_head','pretrained_policy','config','features','stat_features','topology','tabular_pipeline','metrics','normal_reflection','reflection_protocol']:
        copy(f'src/{file}.py',f'src/{file}.py')
    (payload/'src/__init__.py').write_text('')
    copy('scripts/reproduce_stat10_from_raw.py','scripts/reproduce_stat10_from_raw.py')
    for name in ('siglip','dino'):
        copy(f'outputs/full_refit/{name}/result/model.pt',f'weights/{name}/model.pt');copy(f'outputs/full_refit/{name}/config.json',f'weights/{name}/config.json')
        copy(f'outputs/full_refit/{name}/result/probabilities.csv',f'reference/{name}_probabilities.csv')
        with np.load(f'outputs/full_refit/{name}/training.npz',allow_pickle=False) as z:
            order=np.argsort(z['test_ids'].astype(str));np.savez_compressed(payload/f'reference/{name}_geometry.npz',ids=z['test_ids'][order],geometry=z['test_geometry'][order])
    for p in Path('experiments/tabular/models/models_stat_v1/full_train').iterdir():
        if p.suffix=='.cbm' or p.name=='features.json':copy(p,'weights/stat/'+p.name)
    copy('experiments/tabular/models/models_stat_v1/full_train/probabilities.csv','reference/stat_probabilities.csv')
    for name in ('features','topology','stat_v1'):copy(f'data/AIC_data/test_{name}.csv',f'reference/test_{name}.csv')
    copy('experiments/ensembles/reports/20260907_stat10_defects_only_r01/submission.csv','reference/submission.csv')
    q=json.loads(Path('output/spreadsheet/full_refit/blend.manifest.json').read_text())['recipe'];d=json.loads(Path('experiments/ensembles/reports/20260907_fullrefit_stat_pair_r01/stat10.manifest.json').read_text())['recipe']
    (payload/'recipes.json').write_text(json.dumps({'quality':q,'defects':d},indent=2))
    hashes={str(p.relative_to(payload)):sha(p) for p in sorted(payload.rglob('*')) if p.is_file()}
    (payload/'config.json').write_text(json.dumps({'output':'result','payload_sha256':hashes,'reference_only_files':'reference/* are only used in post-computation checks, never as feature/model input'},indent=2))
    archive=out/'payload.tar'
    with tarfile.open(archive,'w') as tar:
        for p in sorted(payload.rglob('*')):
            if p.is_file():tar.add(p,arcname=str(p.relative_to(payload)),recursive=False)
    chunks=[]
    with archive.open('rb') as f:
        while block:=f.read(8*1024*1024):
            name=f'part_{len(chunks):04d}';(out/name).write_bytes(block);chunks.append({'file':name,'sha256':hashlib.sha256(block).hexdigest(),'bytes':len(block)})
    manifest={'chunks':chunks,'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'config_sha256':sha(payload/'config.json'),'payload_sha256':hashes,'raw_download_bytes':sum(x['size'] for x in records)}
    (out/'transfer_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({k:v for k,v in manifest.items() if k not in ('chunks','payload_sha256')}),flush=True)

if __name__=='__main__':main()
