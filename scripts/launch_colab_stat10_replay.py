"""Executed in Colab after transfer: verify, unpack, and run raw inference."""
from pathlib import Path
import json, subprocess, sys

root=Path('/content/audit_stat10_replay_r01')
worker=r'''
import os,json,hashlib,tarfile,time,subprocess,sys,importlib.metadata as metadata
from pathlib import Path
root=Path('/content/audit_stat10_replay_r01');os.chdir(root);start=time.monotonic()
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def status(stage,**extra):
 value={'stage':stage,'seconds':time.monotonic()-start,**extra};Path('execution_status.json').write_text(json.dumps(value));print(json.dumps(value),flush=True)
try:
 status('verifying_payload');parts=Path('/content/audit_replay_parts');manifest=json.loads((parts/'transfer_manifest.json').read_text())
 assert manifest['archive_sha256']=='73182e2b95a994caf8c9d9cac7c11036d2222ec7543c5e9a0c0f8b8682296a58'
 assert manifest['config_sha256']=='1522eeae814af7cc44eb35b756c56294cb899da4551c6428ab0663a7023d3c74'
 archive=root/'payload.tar'
 with archive.open('wb') as dest:
  for entry in manifest['chunks']:
   p=parts/entry['file'];assert p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256']
   with p.open('rb') as source:
    while block:=source.read(8*1024*1024):dest.write(block)
 assert sha(archive)==manifest['archive_sha256']
 with tarfile.open(archive) as tar:tar.extractall(root,filter='data')
 assert sha('config.json')==manifest['config_sha256']
 status('waiting_raw_preparation')
 while True:
  prep=json.loads(Path('preparation_status.json').read_text())
  if prep['stage']=='completed':break
  if prep['stage']=='failed':raise RuntimeError('Environment/raw preparation failed')
  if time.monotonic()-start>2400:raise TimeoutError('Raw preparation deadline')
  time.sleep(10)
 env=json.loads(Path('runtime_versions.json').read_text());actual={k:metadata.version(k) for k in env['pins']}
 assert all(actual[k].split('+')[0]==version for k,version in env['pins'].items())
 Path('runtime_gate.json').write_text(json.dumps({'status':'PASS','actual':actual,'pins':env['pins'],'reference_environment_differs':True},indent=2))
 status('running_raw_inference')
 with Path('inference.log').open('w') as log:
  process=subprocess.run([sys.executable,'scripts/reproduce_stat10_from_raw.py','--config','config.json'],stdout=log,stderr=subprocess.STDOUT,timeout=3600)
 if process.returncode:raise RuntimeError('Inference exited '+str(process.returncode))
 result=json.loads(Path('result/results.json').read_text());status('completed',exact_binary_reproduction=result['exact_binary_reproduction'],changed_cells=result['changed_cells_vs_reference'])
except Exception as error:
 status('failed',error_type=type(error).__name__);raise
'''
path=root/'execute_replay_worker.py'
if path.exists():raise FileExistsError('Execution already dispatched; inspect status')
path.write_text(worker)
log=(root/'execute_replay.log').open('w')
process=subprocess.Popen([sys.executable,str(path)],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'started_remote_pid':process.pid,'root':str(root)}))
