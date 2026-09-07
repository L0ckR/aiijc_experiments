import contextlib,hashlib,io,tempfile,unittest,sys
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from single19_colab_fresh_transport import transport,TransportError,endpoint_hash

class Store:
 def __init__(self,saved):self.saved=saved
 def get(self,name):return self.saved
 def add(self,*a):raise AssertionError('State write forbidden')
 def remove(self,*a):raise AssertionError('State removal forbidden')
class State:
 def __init__(self,saved):self.store=Store(saved)
 @property
 def client(self):raise AssertionError('Auth client forbidden')
 def resolve_session(self,*a):raise AssertionError('Session sync forbidden')
class FreshTransportTests(unittest.TestCase):
 def setUp(self):
  self.saved=NS(endpoint='existing',url='https://stale.invalid',token='STALE_SECRET',kernel_id='kernel',session_id='session')
  self.state=State(self.saved);self.proxy=NS(url='https://fresh.invalid',token='FRESH_SECRET')
 def resolver(self,name,state_obj):self.assertIs(state_obj,self.state);return self.proxy,{'same_endpoint':True,'accelerator':'T4'}
 def test_exec_uses_fresh_token_no_state_mutation(self):
  captures={};client=NS(stop=lambda **kw:captures.update(stop=kw))
  class Runtime:
   def __init__(inner,url,token,**kw):captures.update(url=url,token=token,kwargs=kw);inner._kernel_client=client
   def execute_code(inner,code,**kw):captures.update(code=code,allow_stdin=kw['allow_stdin']);kw['output_hook']({'output_type':'stream','text':'safe FRESH_SECRET'});return []
  with tempfile.TemporaryDirectory() as d:
   state_file=Path(d)/'state.json';state_file.write_text('unchanged');source=Path(d)/'code.py';source.write_text('print(1)');before=hashlib.sha256(state_file.read_bytes()).hexdigest();output=io.StringIO()
   with contextlib.redirect_stdout(output):transport('exec','current',endpoint_hash(self.saved),file=source,state_obj=self.state,resolver=self.resolver,runtime_factory=Runtime)
   self.assertEqual(before,hashlib.sha256(state_file.read_bytes()).hexdigest());self.assertNotIn('FRESH_SECRET',output.getvalue())
  self.assertEqual(captures['token'],'FRESH_SECRET');self.assertEqual(captures['url'],'https://fresh.invalid');self.assertFalse(captures['allow_stdin']);self.assertFalse(captures['stop']['shutdown_kernel'])
  self.assertEqual(self.saved.token,'STALE_SECRET');self.assertEqual(self.saved.url,'https://stale.invalid')
 def test_upload_uses_fresh_proxy_and_bounded_request(self):
  captures={}
  class HTTP:
   def put(inner,url,**kw):captures.update(url=url,**kw);return NS(status_code=201)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x';p.write_bytes(b'fixture')
   transport('upload','current',endpoint_hash(self.saved),file=p,remote_path='/content/single19_giant_transfer/x',state_obj=self.state,resolver=self.resolver,http=HTTP())
  self.assertEqual(captures['params']['colab-runtime-proxy-token'],'FRESH_SECRET');self.assertTrue(captures['url'].startswith('https://fresh.invalid/'));self.assertEqual(captures['timeout'],(5,120));self.assertEqual(self.saved.token,'STALE_SECRET')
 def test_real_sdk_state_file_unchanged(self):
  from colab_cli.state import StateStore,SessionState
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'sessions.json';store=StateStore(str(path));store.add(SessionState(name='current',endpoint='existing',url='https://stale.invalid',token='STALE_SECRET',kernel_id='kernel',session_id='session'))
   state=NS(store=store);before=path.read_bytes();auth=Path(d)/'oauth.json';auth.write_text('private fixture');beforeauth=auth.read_bytes()
   def resolver(name,state_obj):return self.proxy,{'same_endpoint':True,'accelerator':'T4'}
   class HTTP:
    def put(inner,*a,**kw):return NS(status_code=201)
   source=Path(d)/'upload';source.write_bytes(b'fixture')
   transport('upload','current',endpoint_hash(self.saved),file=source,remote_path='/content/single19_giant_transfer/fixture',state_obj=state,resolver=resolver,http=HTTP())
   self.assertEqual(path.read_bytes(),before);self.assertEqual(auth.read_bytes(),beforeauth)
 def test_changed_assignment_rejected_before_transport(self):
  with self.assertRaises(TransportError):transport('exec','current','wrong',state_obj=self.state,resolver=self.resolver)
