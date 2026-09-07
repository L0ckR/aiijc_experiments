import importlib.util,unittest,tempfile,json,hashlib,sys,ast
from pathlib import Path
from unittest import mock
ROOT=Path(__file__).resolve().parents[1];s=ROOT/'scripts/single19_pointnext_colab_bootstrap.py';spec=importlib.util.spec_from_file_location('boot',s);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
class PackageTests(unittest.TestCase):
 def test_inert_no_network_or_environment(self):
  with mock.patch.object(sys,'argv',['bootstrap','--package','missing','--points-cache','missing']),mock.patch.object(b.subprocess,'run',side_effect=AssertionError('must not run')):b.main()
 def test_tamper_missing_extra_and_traversal_reject(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);f=p/'x';f.write_text('x');m={'sha256':{'x':b.sha(f)}};(p/'manifest.json').write_text(json.dumps(m));b.verify(p)
   f.write_text('changed')
   with self.assertRaises(ValueError):b.verify(p)
   f.unlink()
   with self.assertRaises(ValueError):b.verify(p)
   f.write_text('x');extra=p/'torch.py';extra.write_text('malicious')
   with self.assertRaises(ValueError):b.verify(p)
   extra.unlink();(p/'manifest.json').write_text(json.dumps({'sha256':{'../x':'bad'}}))
   with self.assertRaises(ValueError):b.verify(p)
 def test_actual_lock_and_runtime_gate_order(self):
  lock=(ROOT/'reports/single19_pointnext_colab_package/requirements.lock').read_text();logical=lock.replace('\\\n','').splitlines();entries=[l for l in logical if l.strip() and not l.lstrip().startswith('#')]
  self.assertTrue(entries);self.assertTrue(all('--hash=sha256:' in l for l in entries));self.assertTrue(any('torch_cluster-1.6.3%2Bpt25cu124-cp312' in l for l in entries));self.assertTrue(any('torch_scatter-2.1.2%2Bpt25cu124-cp312' in l for l in entries))
  source=(ROOT/'scripts/single19_pointnext_colab_gate.py').read_text();ast.parse(source)
  self.assertLess(source.index("cpu_check=native_checks"),source.index("gpu_check=native_checks"));self.assertLess(source.index("gpu_check=native_checks"),source.index("smoke=fit"));self.assertLess(source.index("smoke=fit"),source.index("status('warm_features')"));self.assertIn('updates!=2',source)
if __name__=='__main__':unittest.main()
