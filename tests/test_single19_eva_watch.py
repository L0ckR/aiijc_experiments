import hashlib,io,json,os,signal,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from scripts import single19_eva_colab_watch as w
from scripts.single19_eva_colab_dispatch import bounded_run
from src.single19_gpu_lease import GPULease,StaleLease,process_identity

class WatchTests(unittest.TestCase):
 def test_pid_reuse_failure_and_completion(self):
  e={'pid':2,'starttime':'3'}
  self.assertFalse(w.dependency(e,e,{'pid':2,'stage':'complete','exitcode':0},'giant'))
  for current,status in [({'pid':2,'starttime':'4'},None),(None,None),(None,{'pid':2,'stage':'failed'}),(None,{'pid':3,'stage':'complete','exitcode':0}),(None,{'pid':2,'stage':'complete','exitcode':1})]:
   with self.assertRaises(RuntimeError):w.dependency(e,current,status,'giant')
  self.assertTrue(w.dependency(e,None,{'pid':2,'stage':'complete','exitcode':0},'giant'))
  self.assertTrue(w.dependency(e,None,{'pid':2,'stage':'complete'},'collector'))
 def test_resource_bounds_and_endpoint(self):
  v={'endpoint_sha256':'abc','accelerator':'T4','gpu_free_bytes':8*1024**3,'disk_free_bytes':28000000000}
  self.assertTrue(w.resources(v,'abc'))
  for k,value in [('endpoint_sha256','bad'),('accelerator','L4'),('gpu_free_bytes',8*1024**3-1),('disk_free_bytes',27999999999)]:
   with self.assertRaises(RuntimeError):w.resources(dict(v,**{k:value}),'abc')
 def test_claim_no_duplicate(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'claim';w.claim(p)
   with self.assertRaises(FileExistsError):w.claim(p)
 def test_collector_inventory_and_tamper(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'independent_audit.json').write_text('{"audit_pass":true}')
   (p/'immutable_manifest.json').write_text(json.dumps({'package_sha256':'package','sha256':{'independent_audit.json':w.sha(p/'independent_audit.json')}}))
   self.assertEqual(len(w.collector_success(p,'package')),64)
   (p/'independent_audit.json').write_text('{"audit_pass":false}')
   with self.assertRaises(RuntimeError):w.collector_success(p,'package')
 def test_review_and_source_drift(self):
  prepared={'eva_archive_sha256':'a','eva_manifest_sha256':'b'}
  w.review_check({'status':'pass','package_archive_sha256':'a','package_manifest_sha256':'b'},prepared)
  with self.assertRaises(RuntimeError):w.review_check({'status':'pass'},prepared)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'source';p.write_text('a');pins={str(p):w.sha(p)};p.write_text('b')
   with self.assertRaises(RuntimeError):w.check_pins(pins)
 def test_lease_conflict_and_uncertain_spawn(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'lease';first=GPULease(path);second=GPULease(path)
   self.assertTrue(first.acquire());self.assertFalse(second.acquire());first.release()
   self.assertTrue(second.acquire());second.begin_spawn();second.release()
   with self.assertRaises(StaleLease):GPULease(path).acquire()
 def test_deadline_terminates_process_group(self):
  with tempfile.TemporaryDirectory() as d:
   marker=Path(d)/'pid'
   code="import os,time;from pathlib import Path;Path("+repr(str(marker))+").write_text(str(os.getpid()));time.sleep(60)"
   before=time.monotonic()
   with self.assertRaises(TimeoutError):bounded_run([sys.executable,'-c',code],.3,d,os.environ.copy(),io.StringIO())
   self.assertLess(time.monotonic()-before,7)
   self.assertIsNone(process_identity(int(marker.read_text())))
 def test_inert_cli_no_auth_or_gpu(self):
  proc=subprocess.run([sys.executable,str(w.ROOT/'scripts/single19_eva_colab_watch.py')],capture_output=True,text=True,timeout=5)
  self.assertEqual(proc.returncode,0);self.assertIn('INERT_NO_NETWORK',proc.stdout)
if __name__=='__main__':unittest.main()
