import json,subprocess,sys,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from scripts.single19_giant_collect_watch import decision,binding,report_path,fresh_artifacts,ROOT
class WatchTests(unittest.TestCase):
 def test_prefix_scope_and_collisions(self):
  for name in ('../escape','reports/../escape','/tmp/single19_test','reports/ordinary'):
   with self.assertRaises(ValueError):report_path(name)
  self.assertEqual(report_path('reports/single19_new'),ROOT/'reports/single19_new')
  with tempfile.TemporaryDirectory() as d:
   prefix=Path(d)/'watch';output=Path(d)/'output';fresh_artifacts(prefix,output)
   Path(str(prefix)+'_status.json').write_text('{}')
   with self.assertRaises(FileExistsError):fresh_artifacts(prefix,output)
 def test_terminal_binding_and_source_pin(self):
  path=str(ROOT/'scripts/single19_giant_colab_watch.py');cmd=b'python\0-u\0scripts/single19_giant_colab_watch.py\0--terminal-rearm-audit\0reports/audit.json\0'
  source={'pid':42,'source_sha256':{path:'good'},'terminal_rearm_audit':'reports/audit.json'}
  with patch('scripts.single19_giant_collect_watch.sha',return_value='good'):
   self.assertEqual(binding(42,cmd,source),'good')
   for pid,command,record in [(43,cmd,source),(42,cmd.replace(b'audit.json',b'wrong.json'),source),(42,b'python\0other.py\0',source),(42,cmd,{**source,'source_sha256':{path:'wrong'}})]:
    with self.assertRaises(RuntimeError):binding(pid,command,record)
 def test_inert_default(self):
  p=subprocess.run([sys.executable,'scripts/single19_giant_collect_watch.py'],capture_output=True,text=True,check=True);self.assertTrue(json.loads(p.stdout)['inert'])
 def test_live_owner_blocks_even_complete_status(self):
  expected={'pid':123,'starttime':'44'}
  self.assertFalse(decision(expected,expected,{'pid':123,'stage':'complete','exitcode':0}))
  self.assertFalse(decision(expected,expected,None))
 def test_only_exact_terminal_success_allows_collect(self):
  expected={'pid':123,'starttime':'44'}
  self.assertTrue(decision(expected,None,{'pid':123,'stage':'complete','exitcode':0}))
  for observed,status in [(None,None),(None,{'pid':123,'stage':'failed'}),(None,{'pid':123,'stage':'complete','exitcode':1}),({'pid':123,'starttime':'45'},{'pid':123,'stage':'complete','exitcode':0}),(None,{'pid':999,'stage':'complete','exitcode':0}),(expected,{'pid':123,'stage':'failed'})]:
   with self.assertRaises(RuntimeError):decision(expected,observed,status)
if __name__=='__main__':unittest.main()
