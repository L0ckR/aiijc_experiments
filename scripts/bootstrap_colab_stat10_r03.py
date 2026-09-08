"""Dispatch dependency-only r03 bootstrap; safe to overlap payload transfer."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path('/content/audit_stat10_replay_r01')
WORKER=r'''
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.metadata as metadata,json,subprocess,sys,time,traceback
from pathlib import Path
root=Path('/content/audit_stat10_replay_r01');os.chdir(root);started=time.monotonic()
pins={'torch':'2.11.0','torchvision':'0.26.0','timm':'1.0.29','numpy':'2.5.2','scipy':'1.18.1','pandas':'3.0.5','catboost':'1.2.10','scikit-learn':'1.9.0','Pillow':'12.3.0'}
def status(stage,**extra):
 value={'stage':stage,'seconds':time.monotonic()-started,**extra};Path('r03_bootstrap_status.tmp').write_text(json.dumps(value));Path('r03_bootstrap_status.tmp').replace('r03_bootstrap_status.json');print(json.dumps(value),flush=True)
def version(name):
 try:return metadata.version(name).split('+')[0]
 except metadata.PackageNotFoundError:return None
try:
 status('installing_runtime')
 Path('requirements_r03.txt').write_text('\n'.join(k+'=='+v for k,v in pins.items())+'\n')
 with Path('install_r03.log').open('w') as log:
  if any(version(k)!=pins[k] for k in ('torch','torchvision')):
   subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--index-url','https://download.pytorch.org/whl/cu128','torch==2.11.0','torchvision==0.26.0'],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
  subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check',*[k+'=='+v for k,v in pins.items() if k not in ('torch','torchvision')]],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
 actual={k:metadata.version(k) for k in pins}
 if any(actual[k].split('+')[0]!=v for k,v in pins.items()):raise RuntimeError('Pinned runtime version mismatch')
 # Import only after installation so no stale binary modules remain loaded.
 import torch,torchvision,timm,numpy,scipy,pandas,catboost,sklearn,PIL
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 value=(torch.ones(4,device='cuda')*2).sum().item()
 if value!=8:raise RuntimeError('CUDA arithmetic smoke failed')
 record={'status':'PASS','pins':pins,'actual':actual,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0),'python':sys.version,'no_raw_download':True,'no_model_inference':True}
 Path('runtime_gate_r03.json').write_text(json.dumps(record,indent=2));status('completed',device=record['device'])
except Exception as error:
 status('failed',error_type=type(error).__name__);Path('bootstrap_failure_r03.txt').write_text(traceback.format_exc());raise
'''
def main(argv=None):
 parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args(argv);compile(WORKER,'bootstrap_worker_r03','exec')
 if args.check_only:
  print(json.dumps({'syntax':'PASS','downloads_raw':False,'runs_model':False}));return
 ROOT.mkdir(parents=True,exist_ok=True);path=ROOT/'bootstrap_worker_r03.py'
 if path.exists():raise FileExistsError('Bootstrap already dispatched; inspect r03_bootstrap_status.json')
 path.write_text(WORKER)
 with (ROOT/'bootstrap_r03.log').open('w') as log:process=subprocess.Popen([sys.executable,str(path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print(json.dumps({'started_remote_pid':process.pid,'status_file':str(ROOT/'r03_bootstrap_status.json')}))
if __name__=='__main__':main()
