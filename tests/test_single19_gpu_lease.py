import json,os,signal,subprocess,sys,tempfile,unittest
from pathlib import Path
from src.single19_gpu_lease import GPULease,StaleLease,process_identity

class LeaseTests(unittest.TestCase):
 def test_exclusive_and_release_on_exception(self):
  with tempfile.TemporaryDirectory() as d:
   a=GPULease(Path(d)/'lease');b=GPULease(Path(d)/'lease')
   with self.assertRaisesRegex(RuntimeError,'fixture'):
    with a:
     self.assertFalse(b.acquire());a.assert_owner();raise RuntimeError('fixture')
   self.assertTrue(b.acquire());b.release();self.assertEqual(json.loads(b.metadata.read_text())['state'],'released')
 def test_stale_owner_fails_closed(self):
  with tempfile.TemporaryDirectory() as d:
   a=GPULease(Path(d)/'lease');a.metadata.write_text(json.dumps({'state':'held','owner':{'pid':999999999,'starttime':'1'}}))
   with self.assertRaises(StaleLease):a.acquire()
   self.assertIsNone(a.file)
 def test_owner_identity_tampering_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   a=GPULease(Path(d)/'lease');a.acquire();r=json.loads(a.metadata.read_text());r['owner']['starttime']='wrong';a.metadata.write_text(json.dumps(r))
   with self.assertRaises(RuntimeError):a.assert_owner()
   a.release()
 def test_live_child_keeps_lock_after_parent_releases_fd(self):
  with tempfile.TemporaryDirectory() as d:
   a=GPULease(Path(d)/'lease');a.acquire()
   a.begin_spawn()
   child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(.4)'],pass_fds=(a.fd,));a.track_child(child.pid)
   a.release();b=GPULease(Path(d)/'lease');self.assertFalse(b.acquire());child.wait()
   with self.assertRaises(StaleLease):b.acquire()
 def test_sigterm_between_popen_and_tracking_preserves_child_lock(self):
  with tempfile.TemporaryDirectory() as d:
   a=GPULease(Path(d)/'lease');child=None
   previous=signal.getsignal(signal.SIGTERM)
   def interrupted(*_):raise InterruptedError('actual SIGTERM in spawn window')
   signal.signal(signal.SIGTERM,interrupted)
   try:
    with self.assertRaises(InterruptedError):
     with a:
      a.begin_spawn()
      child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(.6)'],pass_fds=(a.fd,))
      # Reproduce the handled-signal gap before track_child(child.pid).
      os.kill(os.getpid(),signal.SIGTERM)
      a.track_child(child.pid)
    self.assertIsNone(a.file);self.assertIsNone(a.child)
    self.assertEqual(json.loads(a.metadata.read_text())['state'],'orphaned_spawn')
    self.assertIsNone(child.poll());b=GPULease(Path(d)/'lease');self.assertFalse(b.acquire())
    child.wait()
    with self.assertRaises(StaleLease):b.acquire()
   finally:
    signal.signal(signal.SIGTERM,previous)
    if child is not None:child.wait()
 def test_failed_popen_stays_fail_closed_without_child(self):
  with tempfile.TemporaryDirectory() as d:
   a=GPULease(Path(d)/'lease')
   with self.assertRaises(FileNotFoundError):
    with a:
     a.begin_spawn();subprocess.Popen(['/nonexistent/single19-test'],pass_fds=(a.fd,))
   with self.assertRaises(StaleLease):GPULease(Path(d)/'lease').acquire()
 def test_identity_current_and_missing(self):
  self.assertEqual(process_identity(os.getpid())['pid'],os.getpid());self.assertIsNone(process_identity(999999999))
