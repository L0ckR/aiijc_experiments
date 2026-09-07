"""Runs only after previous current-VM job completes; no authentication or Drive mounting."""
import hashlib,json,os,subprocess,sys,tarfile,time,re,shutil
from pathlib import Path
ARCHIVE_SHA='0c6a102261a9c0012882ba5d46ee2341af0ca426c9068b971b5d59cfc75ac308'
ROOT=Path('/content/single19_giant_compact')
STAGE=Path('/content/single19_giant_transfer')

def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
 if ROOT.exists():raise FileExistsError('Never overwrite/restart a giant job')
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
  process=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  print('CHILD',process.pid,flush=True)
  # The kernel exec is bounded too; signal-based child timeout avoids indefinite downloads.
  import signal
  def timeout_error(*_):raise TimeoutError('Child deadline; inspect existing child before any retry')
  previous=signal.signal(signal.SIGALRM,timeout_error);signal.alarm(timeout)
  try:
   for line in process.stdout:
    line=re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+',r'\1REDACTED',line);log.write(line);log.flush();print(line,end='',flush=True)
   if process.wait():raise RuntimeError('Child failed; inspect logs; no automatic retry')
  finally:signal.alarm(0);signal.signal(signal.SIGALRM,previous)
 with (STAGE/'job.log').open('x') as log:
  try:
   if shutil.disk_usage('/content').free<27354000000:raise RuntimeError('Insufficient27.354GB disk before weights')
   # Verify current-cache eligibility and3074PNG bytes BEFORE weight downloads.
   status('verify_current_cache')
   code="""import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,'.')
from scripts.single19_giant_compact import validate_current_cache,sha
root=Path('/content/single19_aug');validate_current_cache(root)
config=json.loads(Path('config.json').read_text())
for item,digest in config['png_sha256'].items():
 if sha(root/'images'/(item+'.png'))!=digest:raise ValueError('Current PNG mismatch')
print('CURRENT_CACHE3074_PASS',flush=True)
"""
   run([sys.executable,'-c',code],300)
   status('download_pinned_safetensors_only')
   code="""from huggingface_hub import snapshot_download
for model,revision in [('vit_so400m_patch16_siglip_384.v2_webli','5269a45a3c4b03a8efae511eac9bcacdf4bf55e9'),('vit_giantopt_patch16_siglip_384.v2_webli','4776c4a3e299fc5c8545608474c92d8b3a748040')]:
 snapshot_download('timm/'+model,revision=revision,allow_patterns=['model.safetensors','config.json'])
print('PINNED_WEIGHTS_STAGED',flush=True)
"""
   download_env=dict(env,HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='0')
   run([sys.executable,'-c',code],2400,download_env)
   status('runner_smoke_then_full')
   run([sys.executable,'-u','scripts/single19_giant_compact.py','run','--package',str(ROOT),'--cache-mode','current-fast','--restored','/content/single19_aug','--output','/content/single19_giant_compact_result'],14400,dict(env,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
   result=json.loads(Path('/content/single19_giant_compact_result/status.json').read_text())
   if result.get('stage')!='complete':raise RuntimeError('Runner did not complete')
   status('complete',exitcode=0);print('GIANT_PIPELINE_COMPLETE',flush=True)
  except Exception as error:status('failed',error=type(error).__name__);raise
if __name__=='__main__':main()
