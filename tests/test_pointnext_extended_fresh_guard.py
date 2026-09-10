"""CPU-only fresh evidence and shell guards; no third-party dependencies."""
import json,subprocess,sys,tempfile,unittest
from pathlib import Path
RUNNER=Path(__file__).resolve().parents[1]/'scripts/extract_pointnext_native_extended5890_r01.py'
class FreshGuards(unittest.TestCase):
 def test_existing_report_files(self):
  for name in ['failure.json','results.json','progress.json','known16_replay.json']:
   with self.subTest(name=name),tempfile.TemporaryDirectory() as td:
    root=Path(td);out=root/'out';out.mkdir();report=root/'report';report.mkdir();evidence=report/name;evidence.write_bytes(b'original evidence\x00')
    config=root/'config.json';config.write_text(json.dumps({'output':str(out),'report':str(report)}))
    run=subprocess.run([sys.executable,str(RUNNER),'--config',str(config)],capture_output=True,text=True)
    self.assertNotEqual(run.returncode,0);self.assertIn('Existing runtime evidence',run.stderr);self.assertEqual(evidence.read_bytes(),b'original evidence\x00');self.assertEqual(list(out.iterdir()),[]);self.assertEqual({p.name for p in report.iterdir()},{name})
 def test_shell_noclobber(self):
  with tempfile.TemporaryDirectory() as td:
   log=Path(td)/'train.log';log.write_text('original')
   run=subprocess.run(['bash','-o','noclobber','-c','exec printf changed > "$1" 2>&1','guard',str(log)],capture_output=True)
   self.assertNotEqual(run.returncode,0);self.assertEqual(log.read_text(),'original')
if __name__=='__main__':unittest.main()
