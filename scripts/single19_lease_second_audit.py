"""Independent CPU process test of SIGTERM spawn-window lease exclusion."""
import hashlib,json,os,signal,subprocess,sys,tempfile,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.single19_gpu_lease import GPULease,StaleLease,process_identity
OWNER=r'''
import json,signal,subprocess,sys,time
from pathlib import Path
from src.single19_gpu_lease import GPULease
root=Path(sys.argv[1]);point=sys.argv[2]
def term(*_):raise InterruptedError('fixture SIGTERM')
signal.signal(signal.SIGTERM,term)
a=GPULease(root/'lease')
try:
 with a:
  a.begin_spawn()
  if point!='before_popen':
   code="from pathlib import Path;import sys,time; p=Path(sys.argv[1]);\nwhile not (p/'exit_child').exists():time.sleep(.02)\n(p/'child_exiting').write_text('yes')"
   child=subprocess.Popen([sys.executable,'-c',code,str(root)],pass_fds=(a.fd,),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
   (root/'child_pid').write_text(str(child.pid))
   if point=='after_track':a.track_child(child.pid)
  (root/'ready').write_text('yes')
  while True:time.sleep(.02)
except InterruptedError:pass
'''
def wait_until(fn):
 end=time.monotonic()+5
 while not fn():
  if time.monotonic()>end:raise TimeoutError('CPU fixture deadline')
  time.sleep(.02)
def main():
 paths=['src/single19_gpu_lease.py','scripts/single19_patch_pool_pipeline.py'];hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths};rows=[]
 for point in ('before_popen','after_popen','after_track'):
  with tempfile.TemporaryDirectory(prefix='single19-lease-audit-') as d:
   root=Path(d);owner=subprocess.Popen([sys.executable,'-c',OWNER,d,point],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE);child=None
   try:
    wait_until(lambda:(root/'ready').exists());child=int((root/'child_pid').read_text()) if (root/'child_pid').exists() else None
    os.kill(owner.pid,signal.SIGTERM);owner.wait(timeout=5)
    assert owner.returncode==0
    meta=json.loads((root/'lease.json').read_text());expected='orphaned_child' if point=='after_track' else 'orphaned_spawn';assert meta['state']==expected
    b=GPULease(root/'lease');blocked=0
    if child:
     assert process_identity(child) is not None
     for _ in range(5):assert b.acquire() is False;blocked+=1
     (root/'exit_child').write_text('exit');wait_until(lambda:process_identity(child) is None)
    try:b.acquire()
    except StaleLease:stale=True
    else:raise AssertionError('Orphan metadata must require explicit recovery')
    rows.append({'signal_point':point,'owner_returncode':owner.returncode,'metadata_state':meta['state'],'live_child_competitor_denials':blocked,'after_child_exit_stale_rejected':stale,'child_identity_recorded':meta.get('child') is not None})
   finally:
    (root/'exit_child').write_text('exit')
    if owner.poll() is None:owner.terminate();owner.wait(timeout=5)
    if child:wait_until(lambda:process_identity(child) is None)
 assert hashes=={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
 result={'pass':True,'cases':rows,'unchanged_source_sha256':hashes,'gpu_used':False,'rearmed':False,'scope':'CPU dummy subprocesses and temporary lease files only'}
 Path('reports/single19_lease_second_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
