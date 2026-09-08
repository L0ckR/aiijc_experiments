"""Verify both pinned payloads and dispatch exactly the r03 recovery runner."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path('/content/audit_stat10_replay_r01')
WORKER=r'''
import os,json,hashlib,tarfile,time,subprocess,sys,traceback,importlib.metadata as metadata
from pathlib import Path
root=Path('/content/audit_stat10_replay_r01');os.chdir(root);started=time.monotonic()
BASE_SHA='73182e2b95a994caf8c9d9cac7c11036d2222ec7543c5e9a0c0f8b8682296a58'
BASE_CONFIG_SHA='1522eeae814af7cc44eb35b756c56294cb899da4551c6428ab0663a7023d3c74'
RECOVERY_SHA='07d090de305ffd517ffdf5e56e56a933f25e102793c82cf1112ec417922a312b'
CONFIG_SHA='b56c6b4cdf2cdf1e0786dae1bdca6ad9b5f33be01faa45120eeaf5381a10fc98'
RUNNER_SHA='2abbe958c571f4cf35d4943f1b4b912001250465db8c896ccda6ce839010af4d'
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def validate_acceptance(result):
 if result.get('exact_binary_reproduction') is not True or type(result.get('changed_cells_vs_reference')) is not int or result['changed_cells_vs_reference']!=0:
  raise ValueError('Exact binary reproduction requires boolTrue and integerzero')
def inference_command(python):
 return [python,'scripts/reproduce_stat10_from_raw_r03.py','--config','config_recovery_r03.json']
def status(stage,**extra):
 value={'stage':stage,'seconds':time.monotonic()-started,**extra};Path('execution_status_r03.tmp').write_text(json.dumps(value));Path('execution_status_r03.tmp').replace('execution_status_r03.json');print(json.dumps(value),flush=True)
try:
 status('verifying_payloads');archive=root/'payload.tar';parts=Path('/content/audit_replay_parts')
 if not archive.exists():
  manifest=json.loads((parts/'transfer_manifest.json').read_text())
  if manifest['archive_sha256']!=BASE_SHA or manifest['config_sha256']!=BASE_CONFIG_SHA:raise ValueError('Base transfer manifest mismatch')
  with archive.open('wb') as dest:
   for entry in manifest['chunks']:
    part=parts/entry['file']
    if part.stat().st_size!=entry['bytes'] or sha(part)!=entry['sha256']:raise ValueError('Base transfer chunk mismatch')
    with part.open('rb') as source:
     while block:=source.read(8*1024*1024):dest.write(block)
 if sha(archive)!=BASE_SHA:raise ValueError('Original archive checksum')
 recovery=root/'recovery_payload.tar'
 if sha(recovery)!=RECOVERY_SHA:raise ValueError('Recovery archive checksum')
 with tarfile.open(archive) as tar:tar.extractall(root,filter='data')
 if sha('config.json')!=BASE_CONFIG_SHA:raise ValueError('Original config checksum')
 with tarfile.open(recovery) as tar:tar.extractall(root,filter='data')
 if sha('config_recovery_r03.json')!=CONFIG_SHA or sha('scripts/reproduce_stat10_from_raw_r03.py')!=RUNNER_SHA:raise ValueError('Recovery source/config checksum')
 status('waiting_runtime_only')
 while True:
  marker=root/'r03_bootstrap_status.json'
  if marker.exists():
   ready=json.loads(marker.read_text())
   if ready['stage']=='completed':break
   if ready['stage']=='failed':raise RuntimeError('r03 runtime bootstrap failed')
  if time.monotonic()-started>2400:raise TimeoutError('Runtime bootstrap deadline')
  time.sleep(5)
 runtime=json.loads(Path('runtime_gate_r03.json').read_text())
 if runtime['status']!='PASS' or any(metadata.version(k).split('+')[0]!=v for k,v in runtime['pins'].items()):raise RuntimeError('Runtime gate mismatch')
 status('running_r03_png_and_model_inference')
 with Path('inference_recovery_r03.log').open('w') as log:
  process=subprocess.run(inference_command(sys.executable),stdout=log,stderr=subprocess.STDOUT,timeout=3600)
 if process.returncode:raise RuntimeError('r03 inference exited '+str(process.returncode))
 result=json.loads(Path('result_recovery_r03/results.json').read_text())
 validate_acceptance(result)
 status('completed',exact_binary_reproduction=True,changed_cells=0,submission_sha256=result['submission_sha256'])
except Exception as error:
 status('failed',error_type=type(error).__name__);Path('execution_failure_r03.txt').write_text(traceback.format_exc());raise
'''
def main(argv=None):
 parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args(argv);compile(WORKER,'recovery_worker_r03','exec')
 if args.check_only:
  print(json.dumps({'syntax':'PASS','runner':'scripts/reproduce_stat10_from_raw_r03.py','raw_download':'PNG only in runner','requires_exact_binary':True}));return
 ROOT.mkdir(parents=True,exist_ok=True);path=ROOT/'execute_recovery_worker_r03.py'
 if path.exists():raise FileExistsError('r03 execution already dispatched; inspect execution_status_r03.json')
 path.write_text(WORKER)
 with (ROOT/'execute_recovery_r03.log').open('w') as log:process=subprocess.Popen([sys.executable,str(path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print(json.dumps({'started_remote_pid':process.pid,'status_file':str(ROOT/'execution_status_r03.json')}))
if __name__=='__main__':main()
