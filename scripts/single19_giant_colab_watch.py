"""CPU dependency watcher. Named current assignment only; never allocate/authenticate."""
import argparse,hashlib,json,os,subprocess,sys,time,tempfile,selectors
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from single19_colab_contents_monitor import fetch_file,redact
from single19_colab_fresh_proxy import resolve_fresh_proxy,FreshProxyError
ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'reports/single19_giant_compact_package.tar.gz'
EXPECTED_ARCHIVE='0c6a102261a9c0012882ba5d46ee2341af0ca426c9068b971b5d59cfc75ac308'
PREFIX=ROOT/'reports/single19_giant_colab_watch'

class WaitingReads:
 """Transient retries are allowed only for pre-dispatch read-only observations."""
 def __init__(self,deadline,clock=time.monotonic):self.deadline=deadline;self.clock=clock;self.failures=0;self.delay=30
 def read(self,assignment,fetch):
  if self.clock()>=self.deadline:raise TimeoutError('Dependency deadline; no remote mutations')
  transient=None
  try:record=fetch(assignment())
  except FreshProxyError as error:
   if str(error) not in {'assignments_timeout','assignments_connection_error','proxy_expired'}:raise
   transient=str(error);record={'ok':False,'error':transient}
  if not record.get('ok'):
   code=record.get('error','')
   if code in {'transport_timeout','transport_connection_error','transport_request_error'} or (code=='http_status' and record.get('status_code') in {408,429,500,502,503,504}):transient=code
  if transient:
   self.failures+=1;self.delay=min(60,30*2**min(self.failures-1,1));record=dict(record,waiting_retry=True,retry_reason=transient)
  else:self.failures=0;self.delay=30
  if self.clock()>=self.deadline:raise TimeoutError('Dependency deadline; no remote mutations')
  return record

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def identity(pid):
 p=Path('/proc')/str(pid)
 try:
  fields=(p/'stat').read_text().rsplit(')',1)[1].split()
  return None if fields[0]=='Z' else {'starttime':fields[19],'cmd_sha256':sha(p/'cmdline')}
 except FileNotFoundError:return None

def main():
 import requests
 from colab_cli.common import state
 ap=argparse.ArgumentParser();ap.add_argument('--session',default='single19-ui');ap.add_argument('--wait-pid',type=int,default=428781);ap.add_argument('--terminal-rearm-audit');args=ap.parse_args();os.chdir(ROOT)
 prefix=PREFIX if args.terminal_rearm_audit is None else ROOT/'reports/single19_giant_colab_terminal_rearm'
 with Path(str(prefix)+'.claim').open('x') as f:f.write(str(os.getpid()))
 saved=state.store.get(args.session)
 if saved is None:raise RuntimeError('Existing named session absent; no allocation')
 endpoint_sha=hashlib.sha256(saved.endpoint.encode()).hexdigest();current_wait_identity=identity(args.wait_pid);terminal_rearm=args.terminal_rearm_audit is not None
 if terminal_rearm:
  if current_wait_identity is not None:raise RuntimeError('Terminal prerequisite PID is live or reused; no rearm')
  audit_path=Path(args.terminal_rearm_audit);audit=json.loads(audit_path.read_text())
  prior=json.loads((ROOT/'reports/single19_giant_colab_watch_provenance.json').read_text())
  prior_status=json.loads((ROOT/'reports/single19_giant_colab_watch_status.json').read_text())
  if prior.get('wait_pid')!=args.wait_pid or prior.get('assignment_endpoint_sha256')!=endpoint_sha:raise RuntimeError('Prior provenance mismatch')
  if prior.get('pid')!=477420 or prior_status.get('pid')!=477420 or prior_status.get('stage')!='failed' or identity(477420) is not None:raise RuntimeError('Prior watcher is not exact terminal failure')
  if audit.get('endpoint_sha256')!=endpoint_sha or audit.get('pids_terminal')!={'477420':True,'428781':True}:raise RuntimeError('Terminal audit mismatch')
  if audit.get('source_finding','').find('before runtime construction')<0:raise RuntimeError('Failure-before-runtime audit absent')
  expected=prior['wait_identity']
 else:
  expected=current_wait_identity
  if expected is None:raise RuntimeError('Authorized current exec already terminal before capture; reviewed terminal mode required')
  argv=(Path('/proc')/str(args.wait_pid)/'cmdline').read_bytes().split(b'\0')
  if b'single19-ui' not in argv or b'scripts/single19_colab_fast_dispatch.py' not in argv:raise ValueError('Wrong exec PID')
 if sha(ARCHIVE)!=EXPECTED_ARCHIVE:raise ValueError('Wrong final package')
 pinned_files=[ARCHIVE,ROOT/'scripts/single19_giant_colab_dispatch.py',ROOT/'scripts/single19_colab_bounded.py',ROOT/'scripts/single19_colab_fresh_transport.py',ROOT/'scripts/single19_colab_fresh_proxy.py',ROOT/'scripts/single19_colab_contents_monitor.py',Path(__file__)]
 fingerprints={str(p):sha(p) for p in pinned_files}
 provenance={'pid':os.getpid(),'session':args.session,'wait_pid':args.wait_pid,'wait_identity':expected,'terminal_rearm':terminal_rearm,'terminal_rearm_audit':args.terminal_rearm_audit,'assignment_endpoint_sha256':endpoint_sha,'source_sha256':fingerprints,'package_sha256':EXPECTED_ARCHIVE,'poll_seconds':30,'cache_mode':'current-fast','no_oauth_or_assignment_changes':True}
 Path(str(prefix)+'_provenance.json').write_text(json.dumps(provenance,indent=2));last=None
 def status(stage,**kw):
  nonlocal last
  r={'stage':stage,'time':time.time(),'pid':os.getpid(),**kw};Path(str(prefix)+'_status.json').write_text(json.dumps(r,indent=2))
  if stage!=last:print(json.dumps(r),flush=True);last=stage
 def check_assignment():
  current=state.store.get(args.session)
  if current is None or hashlib.sha256(current.endpoint.encode()).hexdigest()!=endpoint_sha:raise RuntimeError('Assignment changed; no dispatch')
  proxy,diagnostics=resolve_fresh_proxy(args.session)
  if diagnostics.get('accelerator')!='T4':raise RuntimeError('Expected current T4 assignment')
  return proxy
 def check_sources():
  for p,h in fingerprints.items():
   if sha(p)!=h:raise RuntimeError('Source changed; no dispatch')
 def cli(command,timeout,marker=None):
  check_assignment();check_sources()
  process=subprocess.Popen([sys.executable,str(ROOT/'scripts/single19_colab_fresh_transport.py')]+command+['--endpoint-sha',endpoint_sha],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  deadline=time.monotonic()+timeout;found=marker is None;sel=selectors.DefaultSelector();sel.register(process.stdout,selectors.EVENT_READ)
  while True:
   if time.monotonic()>deadline:raise TimeoutError('CLI deadline; inspect remote state; no retry')
   events=sel.select(timeout=1)
   for key,_ in events:
    line=key.fileobj.readline()
    if line:
     safe=redact(line);print(safe,end='',flush=True)
     if marker and marker in safe:found=True
    elif process.poll() is not None:sel.close();code=process.wait();returncode=code;break
   else:continue
   break
  if returncode or not found:raise RuntimeError('CLI failed or explicit completion marker absent')
 try:
  start=time.monotonic();waiting_reads=WaitingReads(start+14400)
  with requests.Session() as http:
   while True:
    observed=identity(args.wait_pid)
    if observed is not None and observed!=expected:raise RuntimeError('PID reused; no dispatch')
    record=waiting_reads.read(check_assignment,lambda proxy:fetch_file(http,proxy,'/content/single19_aug/complete.json'))
    complete=False
    if record.get('ok'):
     try:done=json.loads(record['text'])
     except json.JSONDecodeError:done={}
     complete=done.get('stage')=='complete' and done.get('exitcode')==0
     if done.get('exitcode') not in (None,0):raise RuntimeError('Previous job failed; no next dispatch')
    review_path=ROOT/'reports/single19_giant_package_independent_review.json'
    review=json.loads(review_path.read_text()) if review_path.exists() else {}
    review_pass=review.get('status')=='pass' and review.get('archive_sha256')==EXPECTED_ARCHIVE and review.get('safe_paths_unique_regular_files') and review.get('tar_bytes_match_all_manifest_and_local_package_files')
    if complete and observed is None and review_pass:break
    status('waiting_current_completion_and_review',local_exec_live=observed is not None,authoritative_complete=complete,matching_review=bool(review_pass),transient_read_retry=record.get('retry_reason'),next_poll_seconds=waiting_reads.delay)
    if time.monotonic()-start>14400:raise TimeoutError('Dependency deadline; no remote mutations')
    time.sleep(min(waiting_reads.delay,max(0,waiting_reads.deadline-time.monotonic())))
  status('read_only_remote_preflight')
  with tempfile.TemporaryDirectory() as d:
   preflight=Path(d)/'preflight.py';preflight.write_text("""import json,hashlib,shutil,subprocess
from pathlib import Path
root=Path('/content/single19_aug')
assert json.loads((root/'complete.json').read_text())['exitcode']==0
assert hashlib.sha256((root/'bundle_manifest.json').read_bytes()).hexdigest()=='8467bd42eda72a35d7b9d170e166b966c2ef3dc171cf9ed2278f3266c241d50a'
m=json.loads((root/'images_complete.json').read_text());assert m['rows']==8964 and m['all_sha256_verified'] is True
assert shutil.disk_usage('/content').free>=27354000000
free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','--id=0'],text=True).strip())*2**20
assert free>=12*2**30
assert not Path('/content/single19_giant_transfer').exists()
assert not Path('/content/single19_giant_compact').exists()
assert not Path('/content/single19_giant_compact_result').exists()
print('GIANT_PREFLIGHT_PASS',flush=True)
""")
   cli(['exec','-s',args.session,'-f',str(preflight),'--timeout','60'],90,'GIANT_PREFLIGHT_PASS')
   create=Path(d)/'create.py';create.write_text("from pathlib import Path\nPath('/content/single19_giant_transfer').mkdir(exist_ok=False)\nprint('GIANT_STAGE_CREATED',flush=True)\n")
   cli(['exec','-s',args.session,'-f',str(create),'--timeout','60'],90,'GIANT_STAGE_CREATED')
   status('uploading_small_package')
   cli(['upload','-s',args.session,str(ARCHIVE),'/content/single19_giant_transfer/package.tar.gz'],180)
   cli(['upload','-s',args.session,str(ROOT/'scripts/single19_giant_colab_dispatch.py'),'/content/single19_giant_transfer/dispatch.py'],120)
   dispatch=Path(d)/'dispatch.py';dispatch.write_text("from pathlib import Path\nimport hashlib\np=Path('/content/single19_giant_transfer/dispatch.py')\nassert hashlib.sha256(p.read_bytes()).hexdigest()=="+repr(fingerprints[str(ROOT/'scripts/single19_giant_colab_dispatch.py')])+"\nexec(compile(p.read_text(),str(p),'exec'),{'__name__':'__main__'})\n")
   status('remote_pipeline_dispatched')
   cli(['exec','-s',args.session,'-f',str(dispatch),'--timeout','18000'],18100,'GIANT_PIPELINE_COMPLETE')
  status('complete',exitcode=0)
 except Exception as error:status('failed',error_type=type(error).__name__,reason=redact(str(error)));raise
if __name__=='__main__':main()
