"""Pool-only terminal -> shared GPU lease -> patch+pool smoke/full -> paired audit."""
import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.single19_gpu_lease import GPULease,process_identity
ROOT=Path(__file__).resolve().parents[1]
PREFIX=Path('reports/single19_patch_pool_pipeline')
CONTROL=Path('reports/single19_pool_only_fold1')
SMOKE=Path('reports/single19_patch_pool_cuda_smoke')
OUTPUT=Path('models_research/single19_siglip_patch_pool_fold1')
AUDIT=Path('reports/single19_patch_pool_fold1')
WAIT_PID=449822

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def free_gpu():
 return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','--id=0'],text=True,timeout=10).strip())*2**20

def fresh():
 for path in [SMOKE,OUTPUT,AUDIT,Path('reports/single19_patch_pool_smoke.claim')]:
  if path.exists():raise FileExistsError('Fresh output required: '+str(path))

def control_snapshot():
 status=json.loads(Path('reports/single19_pool_only_status.json').read_text())
 if status.get('stage')!='complete' or status.get('exitcode')!=0:raise RuntimeError('Pool-only terminal without successful immutable audit')
 names=['oof_image_fold_1.csv','config.json','history.json','review.json'];hashes={}
 for name in names:
  p=CONTROL/name
  if not p.is_file() or p.stat().st_mode&0o222:raise ValueError('Comparator must be immutable: '+str(p))
  hashes[str(p)]=sha(p)
 config=json.loads((CONTROL/'config.json').read_text());history=json.loads((CONTROL/'history.json').read_text())
 if [r['epoch'] for r in history]!=[1]:raise ValueError('Wrong control budget')
 for key,value in {'epochs':3,'stop_after_epochs':1,'unfreeze_blocks':0,'unfreeze_pool':True,'loss':'metric','batch_size':1,'accumulation':8,'workers':2,'normal_flip':False,'gradient_checkpointing':False,'grad_scale':1024,'head':'models_siglip2_bce_fold1_v1/fold_1.pt'}.items():
  if config.get(key)!=value:raise ValueError('Control recipe mismatch: '+key)
 return hashes

def main():
 os.chdir(ROOT);fresh()
 with Path(str(PREFIX)+'.claim').open('x') as f:f.write(str(os.getpid()))
 expected=process_identity(WAIT_PID)
 if expected is None:raise RuntimeError('Expected pool-only PID already terminal before identity capture; inspect before rearm')
 command_bytes=(Path('/proc')/str(WAIT_PID)/'cmdline').read_bytes()
 if b'scripts/single19_pool_only_pipeline.py' not in command_bytes:raise ValueError('Wrong prerequisite PID')
 expected_cmd=hashlib.sha256(command_bytes).hexdigest()
 protocol=json.loads(Path('reports/single19_patch_pool_protocol.json').read_text())
 fingerprints=dict(protocol['source_sha256'])
 for name in ['scripts/single19_patch_pool_pipeline.py','src/single19_gpu_lease.py','reports/single19_patch_pool_protocol.json','scripts/compare_single_models.py']:fingerprints[name]=sha(name)
 for name,digest in fingerprints.items():
  if sha(name)!=digest:raise ValueError('Preparation source changed: '+name)
 reference=Path.home()/'.cache/huggingface/hub/models--timm--vit_so400m_patch16_siglip_384.v2_webli/refs/main';fingerprints[str(reference)]=sha(reference)
 if reference.read_text().strip()!=protocol['revision']:raise ValueError('Cached revision mismatch')
 record={'pid':os.getpid(),'wait_pid':WAIT_PID,'wait_identity':expected,'wait_cmd_sha256':expected_cmd,'source_sha256':fingerprints,'lease':'reports/single19_gpu_start.lease','required_free_gib':9,'allocator_cap_gib':8,'smoke_steps':2,'epoch_budget':1,'scheduler_horizon':3,'unfreeze_blocks':0,'unfreeze_pool':True,'unfreeze_patch_embed':True,'queued_at':time.time()}
 Path(str(PREFIX)+'_provenance.json').write_text(json.dumps(record,indent=2));last=None;lease=GPULease(record['lease'])
 def status(stage,**kw):
  nonlocal last
  r={'stage':stage,'time':time.time(),'pid':os.getpid(),**kw};Path(str(PREFIX)+'_status.json').write_text(json.dumps(r,indent=2))
  if stage!=last:print(json.dumps(r),flush=True);last=stage
 def check_sources():
  for p,h in fingerprints.items():
   if sha(p)!=h:raise RuntimeError('Source or comparator drift: '+p)
 def run(command,logpath,gpu=False):
  check_sources()
  if gpu:lease.assert_owner()
  env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
  with Path(logpath).open('x') as log:
   if gpu:lease.begin_spawn()
   child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env,pass_fds=(lease.fd,) if gpu else ())
   if gpu:lease.track_child(child.pid)
   print('CHILD',child.pid,logpath,flush=True)
   for line in child.stdout:log.write(line);log.flush();print(line,end='',flush=True)
   code=child.wait()
   if gpu:lease.child_finished()
   if code:raise RuntimeError('Child failed, no automatic retry: '+str(logpath))
 def signal_exit(*_):raise InterruptedError('Pipeline interrupted; preserve outputs and owner audit')
 signal.signal(signal.SIGTERM,signal_exit);signal.signal(signal.SIGINT,signal_exit)
 try:
  start=time.monotonic()
  while True:
   current=process_identity(WAIT_PID)
   if current is None:break
   if current!=expected or sha(Path('/proc')/str(WAIT_PID)/'cmdline')!=expected_cmd:raise RuntimeError('Prerequisite PID identity changed')
   status('waiting_pool_only_terminal')
   if time.monotonic()-start>21600:raise TimeoutError('Prerequisite6hour deadline; no launch')
   time.sleep(30)
  fingerprints.update(control_snapshot());record['control_sha256']={k:v for k,v in fingerprints.items() if k.startswith(str(CONTROL))};Path(str(PREFIX)+'_provenance.json').write_text(json.dumps(record,indent=2))
  start=time.monotonic()
  while True:
   check_sources()
   if lease.acquire():
    # Memory check occurs inside the atomic lease, not before acquiring it.
    available=free_gpu()
    if available>=9*2**30:break
    lease.release();status('waiting_free_gpu',free_bytes=available)
   else:status('waiting_gpu_lease')
   if time.monotonic()-start>21600:raise TimeoutError('GPU6hour deadline; no launch')
   time.sleep(30)
  check_sources();fresh();status('gpu_smoke',free_bytes=available)
  command=protocol['smoke_command'];command=[sys.executable if x=='.venv/bin/python' else x for x in command]
  run(command,'reports/single19_patch_pool_cuda_smoke.log',gpu=True)
  smoke=json.loads((SMOKE/'pool_smoke.json').read_text())
  if smoke['peak_bytes']>8*2**30 or smoke['frozen_parameters_checked']<1 or max(smoke['pool_parameter_updates'].values())<=0:raise ValueError('Smoke failed resource/update audit')
  available=free_gpu();required=max(9*2**30,max(smoke['peak_bytes'],smoke['reserved_bytes'])+int(.75*2**30))
  if available<required:raise RuntimeError('Post-smoke memory headroom unavailable; no full launch/retry')
  record.update(smoke=smoke,free_bytes_before_full=available);Path(str(PREFIX)+'_provenance.json').write_text(json.dumps(record,indent=2));status('training_patch_pool')
  command=protocol['full_command'];command=[sys.executable if x=='.venv/bin/python' else x for x in command]
  run(command,'reports/single19_siglip_patch_pool_fold1.log',gpu=True)
  lease.release();check_sources()
  if [r['epoch'] for r in json.loads((OUTPUT/'history.json').read_text())]!=[1]:raise ValueError('Unexpected completed training budget')
  AUDIT.mkdir(exist_ok=False)
  for name in ['oof_image_fold_1.csv','config.json','history.json']:(AUDIT/name).write_bytes((OUTPUT/name).read_bytes())
  status('matched_audit')
  run([sys.executable,'scripts/compare_single_models.py','--fold','1','--baseline',str(CONTROL/'oof_image_fold_1.csv'),'--candidate',str(AUDIT/'oof_image_fold_1.csv'),'--out',str(AUDIT/'comparison.json')],AUDIT/'comparison.log')
  import pandas as pd
  from sklearn.metrics import average_precision_score
  candidate=pd.read_csv(AUDIT/'oof_image_fold_1.csv',dtype={'item_id':str}).set_index('item_id');control=pd.read_csv(CONTROL/'oof_image_fold_1.csv',dtype={'item_id':str}).set_index('item_id')
  if not candidate.index.is_unique or not control.index.is_unique or set(candidate.index)!=set(control.index):raise ValueError('Comparison IDs mismatch')
  labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[candidate.index,'OUTPUT:quality'];ap={name:float(average_precision_score(labels,frame.loc[candidate.index,'p_OUTPUT:quality'])) for name,frame in [('patch_pool',candidate),('pool_only',control)]}
  (AUDIT/'review.json').write_text(json.dumps({'quality_ap':ap,'quality_ap_delta':ap['patch_pool']-ap['pool_only'],'comparison':json.loads((AUDIT/'comparison.json').read_text()),'control_sha256':record['control_sha256'],'prediction_sha256':sha(AUDIT/'oof_image_fold_1.csv'),'note':'One-epoch/horizon3 matched supervised projection treatment; reused development fold, no ensemble.'},indent=2))
  for p in AUDIT.iterdir():p.chmod(0o444)
  status('complete',exitcode=0)
 except Exception as error:status('failed',error=str(error));raise
 finally:lease.release()
if __name__=='__main__':main()
