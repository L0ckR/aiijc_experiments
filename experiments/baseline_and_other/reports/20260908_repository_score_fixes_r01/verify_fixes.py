"""Bounded CPU verification for the repository review fixes; no model fitting."""
import datetime, hashlib, io, json, os, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
MODULES=['test_precision_contract','test_legacy_pipeline_guards','test_prediction_outputs',
         'test_inference_contract','test_input_guards_v2','test_training_contracts',
         'test_quality_ap_diagnostics','test_package_solution','test_nested_quality_ap_gate',
         'test_train_v2_contract','test_finetune_dinov2_v2_contract','test_nested_seven_gpu_v2_contract']
def main():
    suite=unittest.TestLoader().loadTestsFromNames(MODULES)
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    report=Path(__file__).parent;(report/'verification.log').write_text(stream.getvalue())
    import torch,numpy,pandas
    evidence={'status':'PASS' if result.wasSuccessful() else 'FAIL',
        'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),
        'modules':MODULES,'source_sha256':{str((ROOT/'tests'/(m+'.py')).relative_to(ROOT)):hashlib.sha256((ROOT/'tests'/(m+'.py')).read_bytes()).hexdigest() for m in MODULES},
        'runtime':{'python':sys.version,'torch':torch.__version__,'numpy':numpy.__version__,'pandas':pandas.__version__,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')},
        'scope':'CPU regression fixtures only; no fit, external auth, GPU or challenge score',
        'harness_note':'Earlier invocation used non-package tests.* and one misspelled test module; corrected module paths are all executed here.'}
    (report/'verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(stream.getvalue());print(json.dumps({k:evidence[k] for k in ('status','tests_run','failures','errors','skipped')}))
    if not result.wasSuccessful():raise SystemExit(1)
if __name__=='__main__':main()
