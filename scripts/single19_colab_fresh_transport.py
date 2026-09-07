"""Direct fresh-proxy transport: no CLI app, session sync, auth flow or state writes."""
import argparse,base64,hashlib,json,logging,signal,sys
from pathlib import Path
from urllib.parse import quote
sys.path.insert(0,str(Path(__file__).resolve().parent))
from single19_colab_fresh_proxy import resolve_fresh_proxy
from single19_colab_contents_monitor import redact

class TransportError(RuntimeError):pass

def endpoint_hash(saved):return hashlib.sha256(saved.endpoint.encode()).hexdigest()

def transport(operation,session,expected_endpoint,file=None,remote_path=None,timeout=120,state_obj=None,resolver=resolve_fresh_proxy,runtime_factory=None,http=None):
 if state_obj is None:
  from colab_cli.common import state
  state_obj=state
 saved=state_obj.store.get(session) # Read only; never resolve_session/client/sync_sessions.
 if saved is None or endpoint_hash(saved)!=expected_endpoint:raise TransportError('assignment_identity_mismatch')
 proxy,diagnostics=resolver(session,state_obj=state_obj)
 if not diagnostics.get('same_endpoint') or diagnostics.get('accelerator')!='T4':raise TransportError('wrong_assignment')
 current=state_obj.store.get(session)
 if current is None or endpoint_hash(current)!=expected_endpoint:raise TransportError('assignment_changed_during_lookup')
 if not 0<timeout<=18000:raise TransportError('invalid_deadline')
 if operation=='upload':
  if not remote_path or not Path(remote_path).is_relative_to('/content/single19_giant_transfer') or '..' in Path(remote_path).parts:raise TransportError('invalid_upload_target')
  path=Path(file)
  if not path.is_file() or path.stat().st_size>16*1024**2:raise TransportError('bounded_small_upload_required')
  payload={'name':Path(remote_path).name,'path':remote_path,'type':'file','format':'base64','content':base64.b64encode(path.read_bytes()).decode(),'chunk':1}
  import requests
  owned=http is None;http=requests.Session() if owned else http
  try:
   response=http.put(proxy.url.rstrip('/')+'/api/contents/'+quote(remote_path.strip('/'),safe='/'),params={'authuser':'0','colab-runtime-proxy-token':proxy.token},json=payload,timeout=(5,min(timeout,120)))
   if response.status_code not in (200,201):raise TransportError('upload_http_failure')
  finally:
   if owned:http.close()
  print('FRESH_UPLOAD_OK',flush=True);return
 if operation!='exec':raise TransportError('unsupported_operation')
 if not saved.kernel_id or not saved.session_id:raise TransportError('existing_kernel_session_required')
 if runtime_factory is None:
  from single19_colab_bounded import install_process_local_fix
  install_process_local_fix()
  from colab_cli.runtime import ColabRuntime
  runtime_factory=ColabRuntime
 runtime=runtime_factory(proxy.url,proxy.token,kernel_id=saved.kernel_id,session_id=saved.session_id)
 error_seen=False
 def output(item):
  nonlocal error_seen
  kind=item.get('output_type')
  if kind=='error':error_seen=True;print('REMOTE_EXECUTION_ERROR',flush=True)
  elif kind=='stream':print(redact(item.get('text',''),proxy.token),end='',flush=True)
  elif 'data' in item and 'text/plain' in item['data']:print(redact(item['data']['text/plain'],proxy.token),flush=True)
 try:
  result=runtime.execute_code(Path(file).read_text(),allow_stdin=False,output_hook=output,timeout=timeout)
  if error_seen or any(x.get('output_type')=='error' for x in result):raise TransportError('remote_execution_failed')
 finally:
  # Close only this websocket connection; never shut down/interrrupt the existing kernel.
  client=getattr(runtime,'_kernel_client',None)
  if client is not None:client.stop(shutdown_kernel=False,timeout=5)
 print('FRESH_EXEC_OK',flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('operation',choices=['exec','upload']);p.add_argument('-s','--session',required=True);p.add_argument('--endpoint-sha',required=True);p.add_argument('-f','--file');p.add_argument('--timeout',type=float,default=120);p.add_argument('paths',nargs='*');a=p.parse_intermixed_args()
 logging.disable(logging.CRITICAL) # Third-party debug logs must never serialize transport credentials.
 def expired(*_):raise TransportError('transport_wall_deadline')
 signal.signal(signal.SIGALRM,expired);signal.alarm(int(a.timeout)+15)
 try:
  if a.operation=='upload':
   if len(a.paths)!=2:raise TransportError('upload_requires_two_paths')
   transport(a.operation,a.session,a.endpoint_sha,file=a.paths[0],remote_path=a.paths[1],timeout=a.timeout)
  else:transport(a.operation,a.session,a.endpoint_sha,file=a.file,timeout=a.timeout)
 except BaseException as e:
  # Do not render raw request exceptions, URLs, traceback locals or SDK errors.
  print('FRESH_TRANSPORT_FAILED',str(e) if isinstance(e,TransportError) else type(e).__name__,flush=True);raise SystemExit(1) from None
 finally:signal.alarm(0)
if __name__=='__main__':main()
