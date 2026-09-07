"""Authorized dependency gate: last1 terminal -> free GPU -> smoke -> pool-only fit."""
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REVISION='5269a45a3c4b03a8efae511eac9bcacdf4bf55e9'
BACKBONE='vit_so400m_patch16_siglip_384.v2_webli'
SOURCE=Path('models_siglip2_bce_fold1_v1/fold_1.pt')
OUTPUT=Path('models_research/single19_siglip_pool_only_fold1')
SMOKE=Path('reports/single19_pool_only_cuda_smoke')
AUDIT=Path('reports/single19_pool_only_fold1')
POOL=Path('reports/single19_pool_fold1_independent/oof_image_fold_1.csv')
BASE=Path('reports/single19_metric_fold1_epoch1/oof_image_fold_1.csv')

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def identity(pid):
 try:
  proc=Path('/proc')/str(pid);stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
  if stat[0]=='Z':return None
  return {'starttime':stat[19],'cmd_sha256':hashlib.sha256((proc/'cmdline').read_bytes()).hexdigest()}
 except FileNotFoundError:return None

def free_gpu():
 result=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','--id=0'],capture_output=True,text=True,check=True,timeout=10)
 return int(result.stdout.strip())*2**20

def fresh():
 for path in [OUTPUT,SMOKE,AUDIT]:
  if path.exists():raise FileExistsError('Never duplicate or overwrite '+str(path))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wait-pid',type=int,required=True);args=ap.parse_args();os.chdir(ROOT)
 fresh()
 with Path('reports/single19_pool_only_pipeline.claim').open('x') as f:f.write(str(os.getpid()))
 expected=identity(args.wait_pid)
 if expected is not None:
  argv=(Path('/proc')/str(args.wait_pid)/'cmdline').read_bytes().split(b'\0')
  if b'scripts/finetune_dinov2.py' not in argv or b'models_research/single19_siglip_last1_fold1' not in argv:raise RuntimeError('Wait PID is not the authorized last1 job')
 reference=Path.home()/'.cache/huggingface/hub'/('models--timm--'+BACKBONE)/'refs/main'
 if reference.read_text().strip()!=REVISION:raise RuntimeError('Wrong offline pretrained revision')
 sources=[SOURCE,POOL,BASE,reference,Path('src/dino_stat_net.py'),Path('scripts/finetune_dinov2.py'),Path(__file__),Path('reports/single19_pool_only_protocol.json')]
 hashes={str(p):sha(p) for p in sources}
 provenance={'queued_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pipeline_pid':os.getpid(),'wait_pid':args.wait_pid,'wait_identity':expected,'source_sha256':hashes,'revision':REVISION,'normal_flip':False,'gradient_checkpointing':False,'unfreeze_blocks':0,'unfreeze_pool':True,'executed_epochs':1,'scheduler_horizon':3,'smoke_steps':2,'gpu_allocator_cap_gib':3.5,'initial_required_free_gib':4.0,'full_required_free':'max(4GiB, smoke allocated/reserved peak +0.75GiB)','output':str(OUTPUT)}
 Path('reports/single19_pool_only_provenance.json').write_text(json.dumps(provenance,indent=2))
 last=None
 def status(stage,**extra):
  nonlocal last
  record={'stage':stage,'time':time.time(),'pipeline_pid':os.getpid(),**extra};Path('reports/single19_pool_only_status.json').write_text(json.dumps(record,indent=2))
  if stage!=last:print(json.dumps(record),flush=True);last=stage
 env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
 def run(command,logpath):
  with Path(logpath).open('x') as log:
   child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env)
   print('CHILD',child.pid,logpath,flush=True)
   for line in child.stdout:log.write(line);log.flush();print(line,end='',flush=True)
   if child.wait():raise RuntimeError('Child failed: '+str(logpath))
 def wait_memory(required):
  start=time.monotonic()
  while True:
   available=free_gpu()
   if available>=required:return available
   status('waiting_free_gpu',free_bytes=available,required_bytes=required)
   if time.monotonic()-start>7200:raise TimeoutError('GPU free-memory condition not met in2hours; no launch')
   time.sleep(30)
 try:
  start=time.monotonic()
  while expected is not None:
   observed=identity(args.wait_pid)
   if observed is None:break
   if observed!=expected:raise RuntimeError('Wait PID identity changed; inspect rather than infer completion')
   status('waiting_last1_terminal',wait_pid=args.wait_pid)
   if time.monotonic()-start>7200:raise TimeoutError('Last1 terminal condition not met in2hours; no launch')
   time.sleep(30)
  available=wait_memory(4*2**30);fresh()
  for name,digest in hashes.items():
   if sha(name)!=digest:raise RuntimeError('Source changed while queued: '+name)
  command=[sys.executable,'-u','scripts/finetune_dinov2.py','--head',str(SOURCE),'--backbone',BACKBONE,'--epochs','3','--stop-after-epochs','1','--unfreeze-blocks','0','--unfreeze-pool','--gpu-memory-gib','3.5','--loss','metric','--grad-scale','1024','--batch-size','1','--accumulation','8','--workers','2']
  provenance.update(launch_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),free_bytes_before_smoke=available,command=command)
  Path('reports/single19_pool_only_provenance.json').write_text(json.dumps(provenance,indent=2));status('gpu_smoke',free_bytes=available)
  run(command+['--output',str(SMOKE),'--smoke-steps','2'],'reports/single19_pool_only_cuda_smoke.log')
  smoke=json.loads((SMOKE/'pool_smoke.json').read_text())
  if smoke['frozen_parameters_checked']<1 or max(smoke['pool_parameter_updates'].values())<=0 or smoke['peak_bytes']>3.5*2**30:raise RuntimeError('Pool-only smoke audit invalid')
  required=max(4*2**30,max(smoke['peak_bytes'],smoke['reserved_bytes'])+int(.75*2**30));available=wait_memory(required)
  for name,digest in hashes.items():
   if sha(name)!=digest:raise RuntimeError('Source changed before full launch: '+name)
  if OUTPUT.exists():raise FileExistsError('Full output appeared while smoke was running')
  provenance.update(smoke=smoke,free_bytes_before_full=available,required_free_bytes_before_full=required)
  Path('reports/single19_pool_only_provenance.json').write_text(json.dumps(provenance,indent=2));status('training_pool_only',free_bytes=available)
  run(command+['--output',str(OUTPUT)],'reports/single19_siglip_pool_only_fold1.log')
  history=json.loads((OUTPUT/'history.json').read_text())
  if [r['epoch'] for r in history]!=[1]:raise RuntimeError('Wrong completed budget')
  AUDIT.mkdir(exist_ok=False)
  for name in ['oof_image_fold_1.csv','history.json','config.json']:(AUDIT/name).write_bytes((OUTPUT/name).read_bytes())
  status('paired_audit')
  for label,baseline in [('versus_pool_last4',POOL),('versus_metric_last4',BASE)]:
   run([sys.executable,'scripts/compare_single_models.py','--fold','1','--baseline',str(baseline),'--candidate',str(AUDIT/'oof_image_fold_1.csv'),'--out',str(AUDIT/(label+'.json'))],str(AUDIT/(label+'.log')))
  import numpy as np,pandas as pd
  from sklearn.metrics import average_precision_score
  labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');candidate=pd.read_csv(AUDIT/'oof_image_fold_1.csv',dtype={'item_id':str}).set_index('item_id')
  if not candidate.index.is_unique:raise RuntimeError('Duplicate candidate IDs')
  y=labels.loc[candidate.index,'OUTPUT:quality'].to_numpy();aps={}
  for name,path in [('pool_only',AUDIT/'oof_image_fold_1.csv'),('pool_last4',POOL),('metric_last4',BASE)]:
   frame=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id')
   if not frame.index.is_unique or set(frame.index)!=set(candidate.index):raise RuntimeError('Comparison ID coverage mismatch')
   aps[name]=float(average_precision_score(y,frame.loc[candidate.index,'p_OUTPUT:quality'].to_numpy()))
  review={'quality_ap':aps,'quality_ap_deltas':{name:aps['pool_only']-aps[name] for name in ['pool_last4','metric_last4']},'comparisons':{name:json.loads((AUDIT/(name+'.json')).read_text()) for name in ['versus_pool_last4','versus_metric_last4']},'prediction_sha256':sha(AUDIT/'oof_image_fold_1.csv'),'note':'One-epoch/three-epoch-horizon same-fold causal trainability gate. Frozen transformer plus trainable within-view patch attention pool, not six-view pooling. Existing development fold and calibration are reused; no model blending.'}
  (AUDIT/'review.json').write_text(json.dumps(review,indent=2))
  for file in AUDIT.iterdir():file.chmod(0o444)
  status('complete',exitcode=0,audit=str(AUDIT))
 except Exception as error:status('failed',error=str(error));raise

if __name__=='__main__':main()
