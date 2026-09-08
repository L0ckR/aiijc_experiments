import ast
import unittest
from pathlib import Path

def literal(path,name):
 tree=ast.parse(Path(path).read_text())
 return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))

def worker_functions():
 text=literal('scripts/launch_colab_stat10_recovery_r03.py','WORKER');tree=ast.parse(text)
 selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('validate_acceptance','inference_command')]
 namespace={};exec(compile(ast.Module(body=selected,type_ignores=[]),'pure_worker_functions','exec'),namespace);return namespace,tree

class LauncherTests(unittest.TestCase):
 def test_acceptance_requires_strict_true_integer_zero(self):
  ns,_=worker_functions();check=ns['validate_acceptance'];check({'exact_binary_reproduction':True,'changed_cells_vs_reference':0})
  for exact,changed in [(False,0),(True,1),(True,-1),(True,0.0),(True,False),(1,0),('true',0),(None,0),(True,None)]:
   with self.subTest(exact=exact,changed=changed),self.assertRaises(ValueError):check({'exact_binary_reproduction':exact,'changed_cells_vs_reference':changed})
  with self.assertRaises(ValueError):check({})
 def test_dispatch_exact_r03_and_worker_uses_validator(self):
  ns,tree=worker_functions();self.assertEqual(ns['inference_command']('/runtime/python'),['/runtime/python','scripts/reproduce_stat10_from_raw_r03.py','--config','config_recovery_r03.json'])
  calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
  self.assertTrue(any(n.func.id=='inference_command' for n in calls));self.assertTrue(any(n.func.id=='validate_acceptance' for n in calls))
 def test_cli_adapters_pin_current_source_and_override_argv(self):
  for role,source in [('bootstrap','scripts/bootstrap_colab_stat10_r03.py'),('launcher','scripts/launch_colab_stat10_recovery_r03.py')]:
   path=f'scripts/dispatch_colab_stat10_{role}_r03.py';self.assertEqual(literal(path,'SOURCE'),Path(source).read_text());tree=ast.parse(Path(path).read_text());last=tree.body[-1].value;self.assertIsInstance(last,ast.Call);self.assertEqual(ast.literal_eval(last.args[0]),[])
if __name__=='__main__':unittest.main()
