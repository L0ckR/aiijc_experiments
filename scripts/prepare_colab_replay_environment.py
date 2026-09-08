"""Executed in Colab: start pinned environment and raw-input preparation."""
from pathlib import Path
import json, subprocess, sys

ROOT=Path('/content/audit_stat10_replay_r01')
ROOT.mkdir(exist_ok=True)
worker=r'''
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib,json,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata as metadata
import requests
root=Path('/content/audit_stat10_replay_r01');os.chdir(root);started=time.monotonic()
pins={'torch':'2.11.0','torchvision':'0.26.0','timm':'1.0.29','numpy':'2.5.2','scipy':'1.18.1','pandas':'3.0.5','catboost':'1.2.10','scikit-learn':'1.9.0','Pillow':'12.3.0'}
def status(stage,**extra):
 value={'stage':stage,'seconds':time.monotonic()-started,**extra};Path('preparation_status.json').write_text(json.dumps(value));print(json.dumps(value),flush=True)
try:
 status('installing')
 requirements='\n'.join(k+'=='+v for k,v in pins.items())+'\n';Path('requirements-replay.txt').write_text(requirements)
 assert metadata.version('torch').split('+')[0]==pins['torch'] and metadata.version('torchvision').split('+')[0]==pins['torchvision']
 with Path('install.log').open('w') as log:
  subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check',*[k+'=='+v for k,v in pins.items() if k not in ('torch','torchvision')]],stdout=log,stderr=subprocess.STDOUT,check=True)
 actual={k:metadata.version(k) for k in pins}
 assert all(actual[k].split('+')[0]==v for k,v in pins.items())
 Path('runtime_versions.json').write_text(json.dumps({'pins':pins,'actual':actual,'note':'Colab Torch2.11/cu128 compatibility environment; local reference Torch2.14. Exact output parity is required before declaring binary reproduction.'},indent=2))
 status('downloading_raw');Path('raw').mkdir(exist_ok=True);records=json.loads(Path('raw_ranges.json').read_text());assert len(records)==1338
 def fetch(r):
  p=Path('raw')/(r['id']+r['suffix'])
  if p.exists() and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==r['sha256']:return
  for attempt in range(4):
   try:
    start=r['offset'];end=start+r['size']-1
    with requests.get(r['url'],headers={'Range':f'bytes={start}-{end}'},timeout=(15,180),stream=True) as response:
     if response.status_code!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise ValueError('range contract')
     block=response.raw.read(r['size']+1)
    if len(block)!=r['size'] or hashlib.sha256(block).hexdigest()!=r['sha256']:raise ValueError('raw checksum')
    p.write_bytes(block);return
   except Exception:
    if attempt==3:raise RuntimeError('Download failure '+r['id']) from None
 with ThreadPoolExecutor(4) as pool:
  for n,_ in enumerate(pool.map(fetch,records),1):
   if n%100==0:status('downloading_raw',completed=n,total=1338)
 status('completed',raw_files=1338)
except Exception as e:
 status('failed',error_type=type(e).__name__);raise
'''
path=ROOT/'prepare_environment_worker.py'
if path.exists():
    raise FileExistsError('Preparation worker already dispatched; inspect status')
path.write_text(worker)
log=(ROOT/'prepare_environment.log').open('w')
process=subprocess.Popen([sys.executable,str(path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'started_remote_pid':process.pid,'root':str(ROOT)}))
