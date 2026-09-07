"""Offline negative review against actual EVA validator/AST; no run/weights/GPU."""
import ast,json,tempfile,unittest,hashlib
from pathlib import Path
import numpy as np
from scripts import single19_eva_compact as eva
SOURCE=Path(eva.__file__).read_text()
RUN=next(n for n in ast.parse(SOURCE).body if isinstance(n,ast.FunctionDef) and n.name=='run')
def execute_node(node,namespace):
 exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<actual EVA validation statement>','exec'),namespace)
class NegativeReviewTests(unittest.TestCase):
 def test_revision_and_filename_substitution(self):
  name,revision,_=eva.SPECS['eva_l']
  for path in [f'/tmp/models--timm--{name}/snapshots/wrong/model.safetensors',f'/tmp/models--timm--{name}/snapshots/{revision}/pytorch_model.bin']:
   with self.assertRaises(ValueError):eva.validate_weights(path,'eva_l')
 def test_corrupt_weight_valid_path_rejected_by_actual_run_checksum(self):
  check=next(n for n in RUN.body if isinstance(n,ast.For) and ast.unparse(n.target)=='(key, p)' and 'WEIGHT_SHA' in ast.unparse(n))
  with tempfile.TemporaryDirectory() as d:
   name,revision,_=eva.SPECS['eva_l'];p=Path(d)/('models--timm--'+name)/'snapshots'/revision/'model.safetensors';p.parent.mkdir(parents=True);p.write_bytes(b'corrupt fixture')
   self.assertEqual(eva.validate_weights(p,'eva_l'),p)
   with self.assertRaises(ValueError):execute_node(check,{'weights':{'eva_l':p},'sha':eva.sha,'WEIGHT_SHA':eva.WEIGHT_SHA})
 def test_duplicate_id_and_fold_leakage(self):
  ids=list(map(str,range(3074)));folds=np.r_[np.full(1553,2),np.ones(1521)]
  with self.assertRaises(ValueError):eva.validate_split(ids[:-1]+[ids[0]],folds,[1553,500,1021])
  folds[0]=1
  with self.assertRaises(ValueError):eva.validate_split(ids,folds,[1553,500,1021])
 def test_unique_id_substitution_rejected_by_actual_manifest_order_guard(self):
  check=next(n for n in RUN.body if isinstance(n,ast.If) and ast.unparse(n.test).startswith('ids !='))
  config={'parts':{'train':['a'],'calibration':['b'],'screen':['c']}}
  with self.assertRaises(ValueError):execute_node(check,{'ids':['a','b','substituted'],'config':config})
 def test_partial_artifact_inventory_and_tamper(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);files={}
   for name in eva.ARTIFACT_NAMES:
    p=root/name;p.write_bytes(b'fixture');files[name]={'bytes':p.stat().st_size,'sha256':eva.sha(p)}
   m={'complete':True,'files':files};eva.verify_artifacts(root,m)
   (root/eva.ARTIFACT_NAMES[-1]).unlink()
   with self.assertRaises(ValueError):eva.verify_artifacts(root,m)
   (root/eva.ARTIFACT_NAMES[-1]).write_bytes(b'changed')
   with self.assertRaises(ValueError):eva.verify_artifacts(root,m)
 def test_existing_partial_output_rejected(self):
  check=next(n for n in RUN.body if isinstance(n,ast.If) and ast.unparse(n.test)=='out.exists()')
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(FileExistsError):execute_node(check,{'out':Path(d)})
if __name__=='__main__':unittest.main()
