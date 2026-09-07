"""Advisory local GPU lease: OS flock plus fail-closed owner provenance."""
import fcntl,json,os,time
from pathlib import Path

class StaleLease(RuntimeError):pass

def process_identity(pid):
 try:
  fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
  return None if fields[0]=='Z' else {'pid':pid,'starttime':fields[19]}
 except FileNotFoundError:return None

class GPULease:
 def __init__(self,path):
  self.path=Path(path);self.metadata=Path(str(path)+'.json');self.file=None;self.record=None;self.child=None;self.spawning=False
 @property
 def fd(self):
  if self.file is None:raise RuntimeError('GPU lease not held')
  return self.file.fileno()
 def write(self):
  tmp=Path(str(self.metadata)+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(self.record,indent=2));tmp.replace(self.metadata)
 def acquire(self):
  if self.file is not None:raise RuntimeError('Lease already held')
  file=self.path.open('a+')
  try:fcntl.flock(file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:file.close();return False
  try:
   old=json.loads(self.metadata.read_text()) if self.metadata.exists() else None
   if old and old.get('state')!='released':
    raise StaleLease('Unlocked lease has unreleased owner metadata; inspect owner/child identities before manual recovery')
   self.file=file;self.record={'state':'held','owner':process_identity(os.getpid()),'acquired_at':time.time(),'child':None};self.write();return True
  except Exception:fcntl.flock(file.fileno(),fcntl.LOCK_UN);file.close();self.file=None;raise
 def assert_owner(self):
  if self.file is None or process_identity(os.getpid())!=self.record['owner']:raise RuntimeError('GPU lease ownership changed')
  actual=json.loads(self.metadata.read_text())
  if actual['owner']!=self.record['owner'] or actual['state']!='held':raise RuntimeError('GPU lease metadata changed')
 def begin_spawn(self):
  self.assert_owner()
  if self.child is not None or self.spawning:raise RuntimeError('A GPU spawn is already active')
  # Set the in-memory flag BEFORE any operation that can deliver a handled signal.
  # If Popen succeeds but tracking never runs, release must not LOCK_UN the
  # inherited open-file-description while an untracked child still holds it.
  self.spawning=True;self.record['spawning']=True;self.write()
 def track_child(self,pid):
  self.assert_owner()
  if not self.spawning:raise RuntimeError('begin_spawn must precede Popen and track_child')
  self.child=process_identity(pid)
  if self.child is None:raise RuntimeError('GPU child exited before identity capture')
  self.spawning=False;self.record['child']=self.child;self.record['spawning']=False;self.write()
 def child_finished(self):
  if self.child and process_identity(self.child['pid'])==self.child:raise RuntimeError('GPU child still alive')
  self.child=None;self.record['child']=None;self.write()
 def release(self):
  if self.file is None:return
  alive=self.child and process_identity(self.child['pid'])==self.child
  uncertain=self.spawning
  self.record.update(state='orphaned_spawn' if uncertain else 'orphaned_child' if alive else 'released',released_at=time.time())
  # Child inherits this open file description. On abnormal parent exit, close only:
  # its flock remains held by the live child, preventing an overlapping GPU launch.
  try:self.write()
  finally:
   if not alive and not uncertain:fcntl.flock(self.fd,fcntl.LOCK_UN)
   self.file.close();self.file=None
 def __enter__(self):
  if not self.acquire():raise BlockingIOError('GPU lease busy')
  return self
 def __exit__(self,*_):self.release()
