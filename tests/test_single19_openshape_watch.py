import importlib.util,json,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest import mock
spec=importlib.util.spec_from_file_location('watch',Path(__file__).resolve().parents[1]/'scripts/single19_openshape_watch.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
class WatchTests(unittest.TestCase):
 def test_preparation_rejects_reused_pid_and_provenance(self):
  e={'pid':123,'starttime':'a'};path=str(w.ROOT/'reports/single19_patch_pool_pipeline_provenance.json');pins={path:'p'}
  prep={'wait_identity':e,'wait_cmd_sha256':'c','prerequisite_provenance_sha256':'p','watcher_sha256':w.sha(w.__file__)}
  w.prepared_binding(prep,e,'c',pins)
  for identity,cmd,p in [(dict(e,starttime='b'),'c',pins),(e,'different',pins),(e,'c',{path:'changed'})]:
   with self.assertRaises(RuntimeError):w.prepared_binding(prep,identity,cmd,p)
 def test_terminal_fail_closed(self):
  e={'pid':123,'starttime':'a'};complete={'pid':123,'stage':'complete','exitcode':0}
  self.assertFalse(w.decision(e,e,complete));self.assertTrue(w.decision(e,None,complete))
  for observed,status in [(dict(e,starttime='b'),complete),(None,None),(None,dict(complete,pid=124)),(None,dict(complete,exitcode=1)),(e,dict(complete,stage='failed'))]:
   with self.assertRaises(RuntimeError):w.decision(e,observed,status)
 def test_lease_busy_released_and_orphaned(self):
  from src.single19_gpu_lease import GPULease
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'lease';owner=GPULease(p);self.assertTrue(owner.acquire());self.assertFalse(w.lease_free(p));owner.release();self.assertTrue(w.lease_free(p))
   Path(str(p)+'.json').write_text(json.dumps({'state':'orphaned_spawn'}))
   with self.assertRaises(RuntimeError):w.lease_free(p)
 def test_pin_tampering(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'input';p.write_text('a');pins={str(p):w.sha(p)};w.verify(pins);p.write_text('b')
   with self.assertRaises(RuntimeError):w.verify(pins)
 def test_spawn_failure_never_retries(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'log';fake=mock.Mock(side_effect=OSError('spawn failed'))
   with self.assertRaises(OSError):w.launch_once(['dummy'],p,fake)
   with self.assertRaises(FileExistsError):w.launch_once(['dummy'],p,fake)
   self.assertEqual(fake.call_count,1)
 def test_inert_default_no_process(self):
  with mock.patch.object(sys,'argv',['watch']),mock.patch.object(w,'binding',side_effect=AssertionError('no binding')),mock.patch.object(w.subprocess,'Popen',side_effect=AssertionError('no spawn')):w.main()
 def test_race_refused_by_actual_lease(self):
  from src.single19_gpu_lease import GPULease
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'lease';first=GPULease(p);self.assertTrue(first.acquire());first.release();self.assertTrue(w.lease_free(p));competitor=GPULease(p);self.assertTrue(competitor.acquire());launcher=GPULease(p);self.assertFalse(launcher.acquire());competitor.release()
if __name__=='__main__':unittest.main()
