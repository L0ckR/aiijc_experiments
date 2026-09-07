"""Opt-in CPU dependency watcher; one lease-backed launcher attempt, never retries."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.single19_gpu_lease import process_identity

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def decision(expected,observed,state):
 if observed is not None and observed!=expected:raise RuntimeError('Prerequisite PID reused')
 if state and state.get('pid')!=expected['pid']:raise RuntimeError('Wrong prerequisite status owner')
 if state and state.get('stage')=='failed':raise RuntimeError('Prerequisite failed')
 if observed is not None:return False
 if not state or state.get('stage')!='complete' or state.get('exitcode')!=0:raise RuntimeError('Terminal prerequisite lacks completed audit')
 return True

def lease_free(path):
 """Advisory read-only probe; launcher reacquires atomically and refuses a race."""
 path=Path(path)
 with path.open('r') as f:
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return False
  try:
   metadata=read(str(path)+'.json')
   if metadata.get('state')!='released':raise RuntimeError('Unreleased/orphaned lease requires separate review')
   return True
  finally:fcntl.flock(f,fcntl.LOCK_UN)

def binding(pid):
 expected=process_identity(pid)
 if expected is None:raise RuntimeError('Capture a live exact prerequisite; terminal rearm needs separate review')
 cmd=(Path('/proc')/str(pid)/'cmdline').read_bytes();argv=[x.decode() for x in cmd.split(b'\0') if x]
 if len(argv)!=3 or argv[1]!='-u' or (ROOT/argv[2]).resolve()!=ROOT/'scripts/single19_patch_pool_pipeline.py':raise RuntimeError('Wrong prerequisite command')
 path=ROOT/'reports/single19_patch_pool_pipeline_provenance.json';source=read(path)
 if source.get('pid')!=pid:raise RuntimeError('Wrong prerequisite provenance owner')
 pins={str(path):sha(path)}
 for p,h in source['source_sha256'].items():
  full=Path(p) if Path(p).is_absolute() else ROOT/p
  if sha(full)!=h:raise RuntimeError('Prerequisite source drift')
  pins[str(full)]=h
 if str(ROOT/'scripts/single19_patch_pool_pipeline.py') not in pins:raise RuntimeError('Unpinned prerequisite source')
 return expected,hashlib.sha256(cmd).hexdigest(),pins

def prepared_binding(preparation,expected,cmd_sha,pins):
 if preparation.get('wait_identity')!=expected or preparation.get('wait_cmd_sha256')!=cmd_sha:raise RuntimeError('Prerequisite differs from reviewed preparation')
 path=str(ROOT/'reports/single19_patch_pool_pipeline_provenance.json')
 if preparation.get('prerequisite_provenance_sha256')!=pins.get(path):raise RuntimeError('Prerequisite provenance differs from preparation')
 if preparation.get('watcher_sha256')!=sha(__file__):raise RuntimeError('Watcher differs from prepared source')

def openshape_pins():
 protocol_path=ROOT/'reports/single19_openshape_launch_protocol.json';review_path=ROOT/'reports/single19_openshape_independent_review.json';p=read(protocol_path);r=read(review_path)
 for key in ('package_manifest_sha256','package_archive_sha256','point_cache_manifest_sha256','point_cache_content_key'):
  if r.get(key)!=p.get(key) or not p.get(key):raise RuntimeError('Exact reviewed package/cache required')
 if r.get('status')!='pass' or r.get('loader_rows_bit_exact')!=3074:raise RuntimeError('Complete point-cache review required')
 paths={str(protocol_path):sha(protocol_path),str(review_path):sha(review_path),str(Path(__file__).resolve()):sha(__file__)}
 for name,h in p['source_sha256'].items():paths[str(ROOT/name)]=h
 package=Path(p['package']);paths[str(package/'manifest.json')]=p['package_manifest_sha256'];paths[str(package.with_suffix('.tar.gz'))]=p['package_archive_sha256']
 for name,h in read(package/'manifest.json')['sha256'].items():
  target=package/name
  if not target.resolve().is_relative_to(package):raise RuntimeError('Unsafe package path')
  paths[str(target)]=h
 cache=Path(p['point_cache']);paths[str(cache/'complete.json')]=p['point_cache_manifest_sha256'];paths[str(cache/'points.npy')]=read(cache/'complete.json')['points_sha256'];paths[str(ROOT/p['weights'])]=p['weight_sha256']
 verify(paths);return p,paths

def verify(pins):
 for p,h in pins.items():
  if Path(p).is_symlink() or sha(p)!=h:raise RuntimeError('Pinned input drift: '+Path(p).name)

def launch_once(command,logpath,popen=subprocess.Popen):
 # Exclusive log is an additional durable once-only guard, even if Popen succeeds
 # but a signal interrupts PID tracking. Never terminate/retry an ambiguous child.
 with Path(logpath).open('x') as log:return popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',action='store_true');ap.add_argument('--wait-pid',type=int,default=473879);ap.add_argument('--prefix',default='reports/single19_openshape_watch473879');ap.add_argument('--deadline-seconds',type=int,default=43200);a=ap.parse_args()
 if not a.arm:print('INERT: explicit --arm required');return
 if not 1<=a.deadline_seconds<=86400:raise ValueError('Deadline must be1..86400seconds')
 os.chdir(ROOT);prefix=(ROOT/a.prefix).absolute()
 if prefix.parent!=ROOT/'reports' or not prefix.name.startswith('single19_openshape_watch') or any(x.is_symlink() for x in [prefix,*prefix.parents]):raise ValueError('Dedicated nonsymlink watcher prefix required')
 for suffix in ('.claim','_status.json','_status.json.tmp','_provenance.json','_launcher.log'):
  if Path(str(prefix)+suffix).exists():raise FileExistsError('Fresh watcher prefix required; do not automatically rearm')
 expected,cmd_sha,pins=binding(a.wait_pid)
 preparation_path=ROOT/'reports/single19_openshape_watch_preparation.json';preparation=read(preparation_path);prepared_binding(preparation,expected,cmd_sha,pins)
 protocol,opins=openshape_pins();pins.update(opins);pins[str(preparation_path)]=sha(preparation_path)
 if preparation.get('review_sha256')!=sha(ROOT/'reports/single19_openshape_independent_review.json'):raise RuntimeError('Independent review differs from prepared identity')
 if Path(protocol['output']).exists() or (ROOT/'reports/single19_openshape_launch.claim').exists():raise FileExistsError('OpenShape launcher/output already used')
 with Path(str(prefix)+'.claim').open('x') as f:f.write(str(os.getpid()))
 provenance={'pid':os.getpid(),'wait_identity':expected,'wait_cmd_sha256':cmd_sha,'sha256':pins,'deadline_seconds':a.deadline_seconds,'launch_attempts':0,'race_policy':'advisory lease probe; actual launcher acquire refuses concurrent owner, no retries','review_policy':'exact terminal+complete patch audit and released shared lease, >=6GiB; no metric-based selection'}
 Path(str(prefix)+'_provenance.json').write_text(json.dumps(provenance,indent=2));attempts=0;child=None;last=None
 def status(stage,**extra):
  nonlocal last
  r={'pid':os.getpid(),'stage':stage,'time':time.time(),'launch_attempts':attempts,**extra};tmp=Path(str(prefix)+'_status.json.tmp');tmp.write_text(json.dumps(r,indent=2));tmp.replace(Path(str(prefix)+'_status.json'))
  if stage!=last:print(json.dumps(r),flush=True);last=stage
 def interrupted(*_):raise InterruptedError('Watcher interrupted; never retry an uncertain launcher spawn')
 signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
 try:
  deadline=time.monotonic()+a.deadline_seconds
  while True:
   if time.monotonic()>=deadline:raise TimeoutError('Dependency deadline')
   verify({p:h for p,h in pins.items() if Path(p).stat().st_size<16*2**20})
   observed=process_identity(a.wait_pid)
   if observed and hashlib.sha256((Path('/proc')/str(a.wait_pid)/'cmdline').read_bytes()).hexdigest()!=cmd_sha:raise RuntimeError('Prerequisite command drift')
   try:state=read(ROOT/'reports/single19_patch_pool_pipeline_status.json')
   except (FileNotFoundError,json.JSONDecodeError):state=None
   if not decision(expected,observed,state):status('waiting_exact_patch_terminal');time.sleep(30);continue
   audit=ROOT/'reports/single19_patch_pool_fold1';review=read(audit/'review.json')
   if sha(audit/'oof_image_fold_1.csv')!=review['prediction_sha256']:raise RuntimeError('Patch audit prediction hash mismatch')
   if not lease_free(ROOT/protocol['lease']):status('waiting_released_lease');time.sleep(30);continue
   free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','--id=0'],text=True,timeout=10).strip())*2**20
   if free<6*2**30:status('waiting_free_memory',free_bytes=free);time.sleep(30);continue
   verify(pins)
   attempts=1;status('spawning_once',patch_review_sha256=sha(audit/'review.json'),free_bytes=free)
   child=launch_once([sys.executable,'-u',str(ROOT/'scripts/single19_openshape_launch.py'),'--execute'],str(prefix)+'_launcher.log')
   status('launcher_running',launcher_identity=process_identity(child.pid))
   while child.poll() is None:
    if time.monotonic()>=deadline:raise TimeoutError('Monitoring deadline; launcher left untouched, inspect before any rearm')
    time.sleep(30)
   if child.returncode!=0:raise RuntimeError('Single launcher attempt failed or lease race; no retry')
   if read(Path(protocol['output'])/'status.json').get('stage')!='complete':raise RuntimeError('OpenShape missing terminal completion')
   status('complete',exitcode=0);return
 except Exception as e:
  status('failed',error_type=type(e).__name__,error=str(e),launcher_identity=process_identity(child.pid) if child else None,spawn_uncertain=attempts==1 and child is None)
  raise SystemExit(2)
if __name__=='__main__':main()
