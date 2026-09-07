"""Inert by default. Future reviewed OpenShape smoke/full under shared local GPU lease."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.single19_gpu_lease import GPULease
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');args=ap.parse_args();os.chdir(ROOT)
 if not args.execute:print('PREPARED_ONLY; independent review and explicit --execute required');return
 import hashlib
 def sha(p):
  with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
 config=json.loads(Path('reports/single19_openshape_launch_protocol.json').read_text());review=json.loads(Path('reports/single19_openshape_independent_review.json').read_text())
 if review.get('status')!='pass' or review.get('package_manifest_sha256')!=config['package_manifest_sha256']:raise ValueError('Exact independent package review required')
 for name,h in config['source_sha256'].items():
  if sha(name)!=h:raise ValueError('Prepared source drift: '+name)
 if sha(Path(config['package'])/'manifest.json')!=config['package_manifest_sha256']:raise ValueError('Package identity mismatch')
 from src.single19_openshape_cache import verify_cache
 package_config=json.loads((Path(config['package'])/'config.json').read_text())
 ids=sum([package_config['parts'][p] for p in ['train','calibration','screen']],[])
 if sha(Path(config['point_cache'])/'complete.json')!=config['point_cache_manifest_sha256']:raise ValueError('Cache manifest mismatch')
 cache,_=verify_cache(config['point_cache'],ids,package_config['npz_sha256'],sha(Path(config['package'])/'src/single19_openshape_gate.py'));del cache
 if Path(config['output']).exists():raise FileExistsError('Fresh output required')
 with Path('reports/single19_openshape_launch.claim').open('x') as f:f.write(str(os.getpid()))
 lease=GPULease('reports/single19_gpu_start.lease');child=None
 def interrupted(*_):raise InterruptedError('OpenShape launcher interrupted; inspect child before recovery')
 signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
 try:
  if not lease.acquire():raise RuntimeError('GPU lease busy; not queued/retried')
  free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','--id=0'],text=True,timeout=10).strip())*2**20
  if free<6*2**30:raise RuntimeError('Need6GiB free; no GPU start')
  env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',SINGLE19_OPENSHAPE_LEASE_FD=str(lease.fd))
  command=[sys.executable,'-u',str(Path(config['package'])/'scripts/single19_openshape_compact.py'),'run','--package',config['package'],'--data',str(ROOT/'data/AIC_data'),'--weights',str(ROOT/'data/pretrained/openshape_no_lvis/model.pt'),'--points-cache',config['point_cache'],'--output',config['output']]
  with Path('reports/single19_openshape_run.log').open('x') as log:
   lease.begin_spawn();child=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,pass_fds=(lease.fd,));lease.track_child(child.pid)
   Path('reports/single19_openshape_launch_state.json').write_text(json.dumps({'child_pid':child.pid,'started':time.time(),'command':command,'package_manifest_sha256':config['package_manifest_sha256'],'free_bytes_before':free},indent=2))
   for line in child.stdout:log.write(line);log.flush();print(line,end='',flush=True)
   code=child.wait();lease.child_finished()
   if code:raise RuntimeError('OpenShape child failed; no automatic retry')
  if json.loads((Path(config['output'])/'status.json').read_text()).get('stage')!='complete':raise RuntimeError('Missing authoritative completion')
  print('OPENSHAPE_COMPLETE',flush=True)
 finally:lease.release()
if __name__=='__main__':main()
