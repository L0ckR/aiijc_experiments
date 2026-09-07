"""Inert-by-default EVA one-shot watcher. Preparation uses local files and /proc only."""
import argparse,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.single19_gpu_lease import GPULease,process_identity
PYTHON='/home/lockr/.local/share/uv/tools/google-colab-cli/bin/python'
STAGE='/content/single19_eva_transfer'
LEASE=ROOT/'reports/single19_colab_single19-ui.lease'
SCRIPTS=['scripts/single19_eva_colab_watch.py','scripts/single19_eva_colab_dispatch.py','scripts/single19_eva_fresh_transport.py','scripts/single19_colab_fresh_proxy.py','scripts/single19_colab_bounded.py','scripts/single19_colab_contents_monitor.py','src/single19_gpu_lease.py']
DEPS=[(481437,'single19_giant_colab_terminal_rearm','scripts/single19_giant_colab_watch.py','giant'),(482790,'single19_giant_collect_terminal481437','scripts/single19_giant_collect_watch.py','collector')]

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def atomic(path,value):
 temp=Path(str(path)+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)
def cmdsha(pid):return hashlib.sha256((Path('/proc')/str(pid)/'cmdline').read_bytes()).hexdigest()
def check_pins(pins):
 for path,digest in pins.items():
  if sha(path)!=digest:raise RuntimeError('Pinned file drift: '+str(path))
def dependency(expected,observed,status,kind):
 if observed is not None and observed!=expected:raise RuntimeError('PID reuse')
 if status and status.get('pid')!=expected['pid']:raise RuntimeError('Status owner mismatch')
 if status and status.get('stage')=='failed':raise RuntimeError('Dependency failed')
 if observed is not None:return False
 if not status or status.get('stage')!='complete':raise RuntimeError('Terminal without completion')
 if kind=='giant' and status.get('exitcode')!=0:raise RuntimeError('Giant exitcode missing/nonzero')
 return True

def resources(value,endpoint):
 if value.get('endpoint_sha256')!=endpoint or value.get('accelerator')!='T4':raise RuntimeError('Endpoint/accelerator mismatch')
 if value.get('gpu_free_bytes',0)<8*1024**3:raise RuntimeError('GPU below8GiB')
 if value.get('disk_free_bytes',0)<28000000000:raise RuntimeError('Disk below28GB')
 return True

def claim(path):
 with Path(path).open('x') as f:json.dump({'owner':process_identity(os.getpid()),'no_replay':True},f)

def collector_success(output,package_sha):
 output=Path(output);manifest=read(output/'immutable_manifest.json')
 if manifest.get('package_sha256')!=package_sha or not manifest.get('sha256'):raise RuntimeError('Collector package mismatch')
 if 'independent_audit.json' not in manifest['sha256']:raise RuntimeError('Missing independent audit inventory')
 for relative,digest in manifest['sha256'].items():
  path=output/relative
  if not path.resolve().is_relative_to(output.resolve()) or path.is_symlink() or sha(path)!=digest:raise RuntimeError('Collector artifact mismatch')
 if read(output/'independent_audit.json').get('audit_pass') is not True:raise RuntimeError('Collector audit failed')
 return sha(output/'immutable_manifest.json')

def prepare(path):
 path=Path(path)
 if path.exists():raise FileExistsError('Preparation is immutable; do not overwrite')
 protocol=read(ROOT/'reports/single19_eva_protocol.json');archive=Path(protocol['package_archive']);manifest=ROOT/'reports/single19_eva_compact_package/manifest.json'
 if sha(archive)!=protocol['package_archive_sha256'] or sha(manifest)!=protocol['package_manifest_sha256']:raise RuntimeError('EVA package changed')
 pins={str(ROOT/p):sha(ROOT/p) for p in SCRIPTS}
 pins.update({str(archive):sha(archive),str(manifest):sha(manifest),str(ROOT/'reports/single19_eva_protocol.json'):sha(ROOT/'reports/single19_eva_protocol.json')})
 deps=[]
 for pid,prefix,script,kind in DEPS:
  current=process_identity(pid)
  if current is None:raise RuntimeError('Capture exact live dependency before preparation')
  provpath=ROOT/'reports'/f'{prefix}_provenance.json';statuspath=ROOT/'reports'/f'{prefix}_status.json';prov=read(provpath)
  if prov.get('pid')!=pid:raise RuntimeError('Provenance owner mismatch')
  argv=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
  if not any((ROOT/arg.decode()).resolve()==ROOT/script for arg in argv[1:] if arg and not arg.startswith(b'-')):raise RuntimeError('Wrong dependency executable')
  declared=prov.get('source_sha256',{}).get(str(ROOT/script))
  if declared!=sha(ROOT/script):raise RuntimeError('Dependency source/provenance mismatch')
  pins[str(provpath)]=sha(provpath);pins[str(ROOT/script)]=declared
  for name,digest in prov['source_sha256'].items():
   source=Path(name) if Path(name).is_absolute() else ROOT/name
   if not source.resolve().is_relative_to(ROOT) or sha(source)!=digest:raise RuntimeError('Dependency transitive source drift')
   pins[str(source)]=digest
  deps.append({'identity':current,'cmd_sha256':cmdsha(pid),'provenance':str(provpath),'status':str(statuspath),'kind':kind})
 first,second=map(lambda d:read(d['provenance']),deps)
 if second['wait_identity']!=deps[0]['identity'] or second['wait_cmd_sha256']!=deps[0]['cmd_sha256']:raise RuntimeError('Collector waits wrong Giant')
 for field in ['session','assignment_endpoint_sha256','package_sha256']:
  if first[field]!=second[field]:raise RuntimeError('Dependency assignment/package mismatch')
 value={'prepared_only':True,'source_sha256':pins,'dependencies':deps,'session':first['session'],'endpoint_sha256':first['assignment_endpoint_sha256'],'giant_package_sha256':first['package_sha256'],'collector_output':second['output'],'eva_archive':str(archive),'eva_archive_sha256':sha(archive),'eva_manifest_sha256':sha(manifest),'deadline_seconds':43200,'poll_seconds':30,'network_attempts':0}
 with path.open('x') as f:json.dump(value,f,indent=2)
 return value

def review_check(review,preparation):
 if review.get('status')!='pass' or review.get('package_archive_sha256')!=preparation['eva_archive_sha256'] or review.get('package_manifest_sha256')!=preparation['eva_manifest_sha256']:raise RuntimeError('Exact EVA package review required')

def remote_preflight(endpoint):
 return '''import json,shutil,subprocess
from pathlib import Path
stage=Path('/content/single19_eva_transfer')
if stage.exists() or Path('/content/single19_eva_compact').exists() or Path('/content/single19_eva_compact_result').exists():raise RuntimeError('EVA paths already exist; no replay')
previous=json.loads(Path('/content/single19_giant_transfer/status.json').read_text())
if previous.get('stage')!='complete' or previous.get('exitcode')!=0:raise RuntimeError('Giant not complete')
v=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free','--format=csv,noheader,nounits'],text=True,timeout=15).strip().splitlines()
if len(v)!=1:raise RuntimeError('Require one GPU')
name,free=v[0].rsplit(',',1)
if 'T4' not in name:raise RuntimeError('Wrong GPU')
r={'endpoint_sha256':ENDPOINT,'accelerator':'T4','gpu_free_bytes':int(free)*1024**2,'disk_free_bytes':shutil.disk_usage('/content').free}
print('EVA_RESOURCES '+json.dumps(r),flush=True)
print('EVA_PREFLIGHT_OK',flush=True)
'''.replace('ENDPOINT',repr(endpoint))

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--arm',action='store_true');p.add_argument('--preparation',default='reports/single19_eva_watch_preparation.json');p.add_argument('--prefix',default='reports/single19_eva_colab_watch');p.add_argument('--review',default='reports/single19_eva_independent_review.json');p.add_argument('--watcher-review',default='reports/single19_eva_watch_independent_review.json');a=p.parse_args()
 if a.prepare and a.arm:p.error('Preparation and arm must be separate')
 if a.prepare:prepare(ROOT/a.preparation);print('PREPARED_ONLY_NO_NETWORK');return
 if not a.arm:print('INERT_NO_NETWORK');return
 os.chdir(ROOT);prepared=read(a.preparation);check_pins(prepared['source_sha256']);review_check(read(a.review),prepared)
 watchreview=read(a.watcher_review)
 if watchreview.get('status')!='pass' or watchreview.get('preparation_sha256')!=sha(a.preparation):raise RuntimeError('Exact watcher review required')
 prefix=ROOT/a.prefix
 if prefix.parent!=ROOT/'reports' or not prefix.name.startswith('single19_') or prefix.is_symlink():raise ValueError('Dedicated reports prefix required')
 for suffix in ['.claim','_status.json','_provenance.json','_transport.log']:
  if Path(str(prefix)+suffix).exists():raise FileExistsError('Use fresh prefix; no replay')
 claim(str(prefix)+'.claim');lease=GPULease(LEASE);attempted=False
 pins=dict(prepared['source_sha256']);pins.update({str(Path(a.preparation).resolve()):sha(a.preparation),str(Path(a.review).resolve()):sha(a.review),str(Path(a.watcher_review).resolve()):sha(a.watcher_review)})
 atomic(str(prefix)+'_provenance.json',{'pid':os.getpid(),'preparation':prepared,'preparation_sha256':sha(a.preparation),'source_sha256':pins,'no_retry':True})
 def status(stage,**kw):atomic(str(prefix)+'_status.json',{'pid':os.getpid(),'stage':stage,'time':time.time(),'network_started':attempted,**kw})
 def interrupted(*_):raise InterruptedError('Interrupted; no automatic restart')
 signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
 def transport(operation,file,marker,timeout=120,remote=None):
  nonlocal attempted
  check_pins(pins);lease.assert_owner();attempted=True
  command=[PYTHON,str(ROOT/'scripts/single19_eva_fresh_transport.py'),operation,'-s',prepared['session'],'--endpoint-sha',prepared['endpoint_sha256'],'--timeout',str(timeout)]
  command+= [str(file),remote] if remote else ['-f',str(file)]
  lease.begin_spawn()
  child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,pass_fds=(lease.fd,))
  lease.track_child(child.pid)
  # Transport owns its wall deadline. Keep inherited lease if it survives our failure.
  text,_=child.communicate(timeout=timeout+30);lease.child_finished()
  with Path(str(prefix)+'_transport.log').open('a') as log:log.write(text)
  if child.returncode or marker not in text.splitlines():raise RuntimeError('Transport failed or ambiguous; never replay')
  return text
 def code(name,text):
  path=Path(str(prefix)+'_'+name+'.py')
  with path.open('x') as f:f.write(text)
  return path
 try:
  end=time.monotonic()+prepared['deadline_seconds']
  while True:
   check_pins(pins);done=[]
   for d in prepared['dependencies']:
    current=process_identity(d['identity']['pid'])
    if current is not None and cmdsha(current['pid'])!=d['cmd_sha256']:raise RuntimeError('Dependency command changed')
    try:s=read(d['status'])
    except (FileNotFoundError,json.JSONDecodeError):s=None
    done.append(dependency(d['identity'],current,s,d['kind']))
   if all(done):break
   if time.monotonic()>=end:raise TimeoutError('Local dependency deadline')
   status('waiting_both_exact_dependencies');time.sleep(30)
  auditsha=collector_success(prepared['collector_output'],prepared['giant_package_sha256'])
  if not lease.acquire():raise BlockingIOError('Session dispatch lease busy; no automatic retry')
  status('read_only_preflight',collector_manifest_sha256=auditsha)
  response=transport('exec',code('preflight',remote_preflight(prepared['endpoint_sha256'])),'EVA_PREFLIGHT_OK')
  record=json.loads(next(line[len('EVA_RESOURCES '):] for line in response.splitlines() if line.startswith('EVA_RESOURCES ')))
  resources(record,prepared['endpoint_sha256']);status('staging_once',resources=record)
  transport('exec',code('stage',"from pathlib import Path\nPath('/content/single19_eva_transfer').mkdir()\nprint('EVA_STAGE_OK',flush=True)\n"),'EVA_STAGE_OK')
  for local,remote in [(prepared['eva_archive'],'package.tar.gz'),(a.review,'review.json'),(ROOT/'scripts/single19_eva_colab_dispatch.py','dispatch.py')]:
   transport('upload',local,'FRESH_UPLOAD_OK',remote=STAGE+'/'+remote)
  status('dispatch_once')
  dispatch="import runpy\nrunpy.run_path('/content/single19_eva_transfer/dispatch.py',run_name='__main__')\n"
  transport('exec',code('dispatch',dispatch),'EVA_PIPELINE_COMPLETE',18000)
  status('complete',exitcode=0)
 except BaseException as error:
  # An ambiguous remote child can outlive the local connection. Preserve an
  # unreleased lease record and durable claim even if transport already exited.
  if attempted and lease.file is not None:lease.spawning=True
  status('failed',error_type=type(error).__name__,recovery='manual_inspection_only_no_replay');raise SystemExit(2) from None
 finally:lease.release()
if __name__=='__main__':main()
