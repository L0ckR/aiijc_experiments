"""Inert by default. Future dedicated Colab path only; never changes base Python."""
import argparse,json,hashlib,os,subprocess,sys,shutil,time
from pathlib import Path

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(pkg):
 m=json.loads((pkg/'manifest.json').read_text())['sha256']
 actual={str(p.relative_to(pkg)) for p in pkg.rglob('*') if p.is_file()}
 if actual!=set(m)|{'manifest.json'}:raise ValueError('Unexpected package file inventory')
 for n,h in m.items():
  p=pkg/n
  if Path(n).is_absolute() or '..' in Path(n).parts or p.is_symlink() or not p.resolve().is_relative_to(pkg) or sha(p)!=h:raise ValueError('Package pin/path mismatch')
 return m

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--package',required=True);ap.add_argument('--points-cache',required=True);ap.add_argument('--root',default='/content/single19_pointnext_isolated');ap.add_argument('--lease',required=True);ap.add_argument('--priority-proof',required=True);a=ap.parse_args()
 if not a.execute:print('INERT: explicit --execute required, no environment/network/GPU activity');return
 if sys.version_info[:2]!=(3,12):raise RuntimeError('Exact CPython3.12 runtime required')
 pkg=Path(a.package).resolve();verify(pkg);root=Path(a.root)
 if root.parent!=Path('/content') or not root.name.startswith('single19_pointnext_') or root.exists() or root.is_symlink():raise ValueError('Fresh dedicated/content root required')
 if shutil.disk_usage('/content').free<16*2**30:raise RuntimeError('Need16GiB free isolated environment budget')
 root.mkdir();(root/'claim').write_text(str(os.getpid()));status=root/'bootstrap_status.json';stage='create_venv'
 def record(**kw):status.write_text(json.dumps({'stage':stage,'time':time.time(),**kw},indent=2));print(stage,flush=True)
 try:
  record();subprocess.run([sys.executable,'-m','venv',str(root/'venv')],check=True,timeout=90);python=root/'venv/bin/python';env=dict(os.environ,PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_INPUT='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(pkg),HF_HUB_OFFLINE='1');env.pop('PYTHONHOME',None)
  stage='install_hash_locked_wheels';record()
  with (root/'install.log').open('x') as log:subprocess.run([str(python),'-m','pip','install','--index-url','https://pypi.org/simple','--require-hashes','--only-binary=:all:','--no-cache-dir','--timeout','30','--retries','0','-r',str(pkg/'requirements.lock')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=2400)
  verify(pkg);stage='runtime_provenance';record()
  check="import json,importlib.metadata as m; from pathlib import Path; import hashlib,torch_pointcloud,torch; c=json.load(open('config.json')); base=Path(torch_pointcloud.__file__).parent; assert torch.__version__=='2.5.1+cu124'; assert all(hashlib.sha256((base/n).read_bytes()).hexdigest()==h for n,h in c['pointcloud_source_sha256'].items()); print(json.dumps({n:m.version(n) for n in ['torch','torch-cluster','torch-scatter','torch-pointcloud','torch-geometric']}))"
  with (root/'versions.json').open('x') as log:subprocess.run([str(python),'-c',check],cwd=pkg,env=dict(env,CUDA_VISIBLE_DEVICES=''),stdout=log,check=True,timeout=60)
  stage='equivalence_smoke_then_gate';record()
  with (root/'gate.log').open('x') as log:
   command=[str(python),str(pkg/'gate.py'),'--execute','--package',str(pkg),'--points-cache',str(Path(a.points_cache).resolve()),'--output',str(root/'result'),'--lease',str(Path(a.lease).resolve()),'--priority-proof',str(Path(a.priority_proof).resolve())]
   child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT);record(child_pid=child.pid);code=child.wait(timeout=14520)
  if code or json.loads((root/'result/status.json').read_text()).get('stage')!='complete':raise RuntimeError('Gate failed, no retry')
  stage='complete';record(exitcode=0)
 except Exception as e:stage='failed';record(error_type=type(e).__name__);raise
if __name__=='__main__':main()
