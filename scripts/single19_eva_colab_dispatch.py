"""Runs only after previous current-VM job completes; no authentication or Drive mounting."""
import hashlib,json,os,subprocess,sys,tarfile,time,re,shutil
from pathlib import Path
ARCHIVE_SHA='6479286c4d65cb7a31681ba8b9fc0c3f2c7cdd86a63f5f0ed62c11c1e82766a7'
ROOT=Path('/content/single19_eva_compact')
STAGE=Path('/content/single19_eva_transfer')

def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def bounded_run(command,timeout,cwd,environment,log):
 import signal
 process=subprocess.Popen(command,cwd=cwd,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
 def expired(*_):raise TimeoutError('Child process-group deadline')
 previous=signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,timeout)
 try:
  for line in process.stdout:
   line=re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+',r'\1REDACTED',line)
   log.write(line);log.flush();print(line,end='',flush=True)
  if process.wait():raise RuntimeError('Child failed; no retry')
 except BaseException:
  signal.setitimer(signal.ITIMER_REAL,0)
  try:os.killpg(process.pid,signal.SIGTERM)
  except ProcessLookupError:pass
  try:process.wait(timeout=5)
  except subprocess.TimeoutExpired:pass
  try:os.killpg(process.pid,signal.SIGKILL)
  except ProcessLookupError:pass
  process.wait(timeout=5)
  raise
 finally:
  signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
  process.stdout.close()

def main():
 if ROOT.exists():raise FileExistsError('Never overwrite/restart an EVA job')
 with (STAGE/'dispatch.claim').open('x') as f:f.write(str(os.getpid()))
 if digest(STAGE/'package.tar.gz')!=ARCHIVE_SHA:raise ValueError('Final package SHA mismatch')
 ROOT.mkdir()
 with tarfile.open(STAGE/'package.tar.gz') as tar:
  names=set()
  for member in tar.getmembers():
   path=Path(member.name)
   if member.name in names or not member.isfile() or path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe package')
   names.add(member.name)
  tar.extractall(ROOT,filter='data')
 status_path=STAGE/'status.json'
 def status(stage,**kw):
  data={'stage':stage,'time':time.time(),**kw};status_path.write_text(json.dumps(data));print(json.dumps(data),flush=True)
 env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1')
 def run(command,timeout,environment=env):
  bounded_run(command,timeout,ROOT,environment,log)
 with (STAGE/'job.log').open('x') as log:
  try:
   if shutil.disk_usage('/content').free<28000000000:raise RuntimeError('Insufficient28GB disk before weights')
   # Verify current-cache eligibility and3074PNG bytes BEFORE weight downloads.
   status('verify_current_cache')
   code="""import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,'.')
from scripts.single19_eva_compact import validate_current_cache,sha
root=Path('/content/single19_aug');validate_current_cache(root)
config=json.loads(Path('config.json').read_text())
for item,digest in config['png_sha256'].items():
 if sha(root/'images'/(item+'.png'))!=digest:raise ValueError('Current PNG mismatch')
print('CURRENT_CACHE3074_PASS',flush=True)
"""
   run([sys.executable,'-c',code],300)
   status('download_pinned_safetensors_only')
   code="""from huggingface_hub import snapshot_download
for model,revision in [('vit_so400m_patch16_siglip_384.v2_webli','5269a45a3c4b03a8efae511eac9bcacdf4bf55e9'),('eva02_large_patch14_448.mim_m38m_ft_in22k_in1k','fae13da496eea422cb162dfdb693dc125b68f04d')]:
 snapshot_download('timm/'+model,revision=revision,allow_patterns=['model.safetensors','config.json'])
print('PINNED_WEIGHTS_STAGED',flush=True)
"""
   download_env=dict(env,HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='0')
   run([sys.executable,'-c',code],2400,download_env)
   status('runner_smoke_then_full')
   run([sys.executable,'-u','scripts/single19_eva_compact.py','run','--package',str(ROOT),'--package-archive',str(STAGE/'package.tar.gz'),'--review',str(STAGE/'review.json'),'--cache-mode','current-fast','--restored','/content/single19_aug','--output','/content/single19_eva_compact_result'],14400,dict(env,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
   result=json.loads(Path('/content/single19_eva_compact_result/status.json').read_text())
   if result.get('stage')!='complete':raise RuntimeError('Runner did not complete')
   status('complete',exitcode=0);print('EVA_PIPELINE_COMPLETE',flush=True)
  except Exception as error:status('failed',error=type(error).__name__);raise
if __name__=='__main__':main()
