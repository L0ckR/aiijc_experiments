"""CPU local prerequisite watcher. No network until exact Giant owner terminates successfully."""
import argparse,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
COLAB_PYTHON='/home/lockr/.local/share/uv/tools/google-colab-cli/bin/python'

def identity(pid):
 try:
  f=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
  return None if f[0]=='Z' else {'pid':pid,'starttime':f[19]}
 except FileNotFoundError:return None

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def decision(expected,observed,status):
 if observed is not None and observed!=expected:raise RuntimeError('Prerequisite PID identity changed')
 if status and status.get('pid')!=expected['pid']:raise RuntimeError('Prerequisite status owner mismatch')
 if status and status.get('stage')=='failed':raise RuntimeError('Prerequisite failed; no collection')
 if observed is not None:return False
 if not status or status.get('stage')!='complete' or status.get('exitcode')!=0:raise RuntimeError('Prerequisite terminal without successful completion')
 return True

def report_path(value):
 path=Path(value)
 if not path.is_absolute():path=ROOT/path
 if path.parent!=ROOT/'reports' or not path.name.startswith('single19_') or any(p.is_symlink() for p in [path,*path.parents]):raise ValueError('Use a dedicated nonsymlink reports/single19_* path')
 return path

def binding(wait_pid,cmd,source):
 if source.get('pid')!=wait_pid:raise RuntimeError('Wrong prerequisite provenance')
 argv=[v.decode() for v in cmd.split(b'\0') if v]
 script=ROOT/'scripts/single19_giant_colab_watch.py'
 if not any((ROOT/arg).resolve()==script for arg in argv[1:] if not arg.startswith('-')):raise RuntimeError('Unexpected prerequisite executable')
 declared=source.get('source_sha256',{}).get(str(script))
 if declared is None or declared!=sha(script):raise RuntimeError('Watcher source differs from prerequisite provenance')
 audit=source.get('terminal_rearm_audit')
 if audit:
  if '--terminal-rearm-audit' not in argv or argv[argv.index('--terminal-rearm-audit')+1]!=audit:raise RuntimeError('Terminal rearm command/provenance mismatch')
 elif '--terminal-rearm-audit' in argv:raise RuntimeError('Unexpected terminal rearm command')
 return declared

def fresh_artifacts(prefix,output):
 if output.exists():raise FileExistsError('Collection output already exists')
 for suffix in ('.claim','_provenance.json','_status.json','_status.json.tmp','_collection.log'):
  if Path(str(prefix)+suffix).exists():raise FileExistsError('Use a fresh collector prefix; preserve earlier attempt')


def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',action='store_true');p.add_argument('--wait-pid',type=int,default=469686);p.add_argument('--deadline-seconds',type=int,default=43200);p.add_argument('--watch-prefix',default='reports/single19_giant_colab_watch');p.add_argument('--prefix',default='reports/single19_giant_collect_watch');p.add_argument('--output',default='reports/single19_giant_collected');a=p.parse_args()
 if not a.arm:print(json.dumps({'inert':True,'requires':'explicit --arm'}));return
 if a.deadline_seconds<1:p.error('Positive bounded deadline required')
 os.chdir(ROOT);prefix=report_path(a.prefix);watch_prefix=report_path(a.watch_prefix);output=report_path(a.output)
 if len({prefix,watch_prefix,output})!=3:raise ValueError('Separate prerequisite, collector and output paths required')
 watch_status=Path(str(watch_prefix)+'_status.json');watch_provenance=Path(str(watch_prefix)+'_provenance.json')
 fresh_artifacts(prefix,output);expected=identity(a.wait_pid)
 if expected is None:raise RuntimeError('Capture a live prerequisite before arming')
 cmd=(Path('/proc')/str(a.wait_pid)/'cmdline').read_bytes()
 source=json.loads(watch_provenance.read_text());watch_source_sha=binding(a.wait_pid,cmd,source)
 package=ROOT/'reports/single19_giant_compact_package';archive=Path(str(package)+'.tar.gz')
 if output.exists():raise FileExistsError('Collection output already exists')
 paths=[Path(__file__),ROOT/'scripts/single19_giant_collect.py',ROOT/'scripts/single19_colab_fresh_proxy.py',ROOT/'scripts/single19_colab_oof_contents.py',ROOT/'scripts/single19_giant_colab_watch.py',ROOT/'src/metrics.py',package/'manifest.json',archive]
 pins={str(path):sha(path) for path in paths}
 for name,digest in source['source_sha256'].items():
  path=Path(name)
  if not path.is_absolute():path=ROOT/path
  if not path.resolve().is_relative_to(ROOT) or sha(path)!=digest:raise RuntimeError('Prerequisite source drift')
  pins[str(path)]=digest
 if pins[str(archive)]!=source['package_sha256']:raise RuntimeError('Prerequisite package changed')
 for name,digest in json.loads((package/'manifest.json').read_text())['sha256'].items():
  path=package/name
  if not path.resolve().is_relative_to(package) or sha(path)!=digest:raise RuntimeError('Package integrity mismatch')
  pins[str(path)]=digest
 with Path(str(prefix)+'.claim').open('x') as f:f.write(str(os.getpid()))
 provenance={'pid':os.getpid(),'wait_identity':expected,'wait_cmd_sha256':hashlib.sha256(cmd).hexdigest(),'prerequisite_provenance_sha256':sha(watch_provenance),'source_sha256':pins,'session':source['session'],'assignment_endpoint_sha256':source['assignment_endpoint_sha256'],'package_sha256':source['package_sha256'],'output':str(output),'deadline_seconds':a.deadline_seconds,'poll_seconds':30,'network_attempts':0,'watch_prefix':str(watch_prefix),'collector_prefix':str(prefix),'watcher_source_sha256_from_prerequisite':watch_source_sha}
 Path(str(prefix)+'_provenance.json').write_text(json.dumps(provenance,indent=2));last=None
 def status(stage,**kwargs):
  nonlocal last
  value={'pid':os.getpid(),'stage':stage,'time':time.time(),**kwargs};temporary=Path(str(prefix)+'_status.json.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(Path(str(prefix)+'_status.json'))
  if stage!=last:print(json.dumps(value),flush=True);last=stage
 def check():
  if sha(watch_provenance)!=provenance['prerequisite_provenance_sha256']:raise RuntimeError('Prerequisite provenance changed')
  for path,digest in pins.items():
   if sha(path)!=digest:raise RuntimeError('Pinned source/package changed')
 def interrupted(*_):raise InterruptedError('Collector watcher interrupted')
 signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
 try:
  end=time.monotonic()+a.deadline_seconds
  while True:
   check();observed=identity(a.wait_pid)
   if observed is not None and hashlib.sha256((Path('/proc')/str(a.wait_pid)/'cmdline').read_bytes()).hexdigest()!=provenance['wait_cmd_sha256']:raise RuntimeError('Prerequisite command changed')
   try:state=json.loads(watch_status.read_text())
   except (FileNotFoundError,json.JSONDecodeError):state=None
   if decision(expected,observed,state):break
   if time.monotonic()>=end:raise TimeoutError('Local prerequisite deadline')
   status('waiting_exact_giant_terminal',network_attempts=0);time.sleep(30)
  check();status('collecting_once',network_attempts=1)
  command=[COLAB_PYTHON,str(ROOT/'scripts/single19_giant_collect.py'),'--collect','--session',source['session'],'--expected-endpoint-sha256',source['assignment_endpoint_sha256'],'--package',str(package),'--output',str(output)]
  with Path(str(prefix)+'_collection.log').open('x') as log:
   result=subprocess.run(command,stdout=log,stderr=subprocess.DEVNULL,timeout=330,env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2'))
  if result.returncode:raise RuntimeError('One collection attempt failed; no automatic retry')
  check();audit=json.loads((output/'independent_audit.json').read_text())
  if audit.get('audit_pass') is not True:raise RuntimeError('Independent result audit failed')
  snapshot={str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file()}
  (output/'immutable_manifest.json').write_text(json.dumps({'sha256':snapshot,'package_sha256':source['package_sha256']},indent=2))
  for path in output.rglob('*'):
   if path.is_file():path.chmod(0o444)
  output.chmod(0o555);status('complete',network_attempts=1,advance=audit['advance'],mean_delta=audit['mean_delta'])
 except Exception as error:status('failed',error_type=type(error).__name__);raise SystemExit(2)
if __name__=='__main__':main()
