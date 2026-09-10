import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from scripts.colab_stack7_pipeline import completed_full, quarantine_existing, replace_paths, repin, quarantine_incomplete, validate_prediction


class PipelineTests(unittest.TestCase):
    def test_recursive_path_rewrite_is_prefix_bounded(self):
        value={"p":"/old/run/a","same":"/old/running","xs":["/old/run",3]}
        self.assertEqual(replace_paths(value,{"/old/run":"/new"}),{"p":"/new/a","same":"/old/running","xs":["/new",3]})

    def test_repin_rejects_missing_input(self):
        with self.assertRaises(FileNotFoundError): repin({"input_sha256":{"definitely_missing": "x"}})

    def test_quarantine_refuses_foreign_path_and_preserves_owned_bytes(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as foreign:
            work=Path(td); owned=work/"partial"; owned.write_bytes(b"checkpoint")
            moved=quarantine_incomplete(owned,work)
            self.assertFalse(owned.exists()); self.assertEqual(moved.read_bytes(),b"checkpoint")
            bad=Path(foreign)/"x";bad.write_text("x")
            with self.assertRaises(ValueError): quarantine_incomplete(bad,work)

    def test_prediction_contract_requires_exact_ids_shape_and_finite(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"p.npz";np.savez(p,item_id=np.array(["a","b"]),probability=np.full((2,11),.5))
            self.assertEqual(validate_prediction(p,["a","b"]).shape,(2,11))
            with self.assertRaises(ValueError): validate_prediction(p,["b","a"])

    def test_completed_full_accepts_distinct_cpu_and_gpu_replay_schemas(self):
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); fit=root/"fit";fit.mkdir();(fit/"predictions.npz").write_bytes(b"p")
            pred=hashlib.sha256(b"p").hexdigest();job={"id":"full_x","output_dir":str(fit)};ck=root/"m";ck.write_bytes(b"m")
            report={"status":"completed","job_id":"full_x","prediction_sha256":pred,"checkpoint":str(ck),"checkpoint_sha256":hashlib.sha256(b"m").hexdigest()}
            (fit/"fit_report.json").write_text(json.dumps(report));rsha=hashlib.sha256((fit/"fit_report.json").read_bytes()).hexdigest()
            rp=root/"independent_audits/full_x";rp.mkdir(parents=True)
            (rp/"replay.json").write_text(json.dumps({"status":"PASS","prediction_sha256":pred,"max_abs_delta":0.,"fit_report_sha256":rsha}))
            self.assertTrue(completed_full(job,root))
            (rp/"replay.json").write_text(json.dumps({"status":"completed","passed":True,"predictions_sha256":pred,"raw_max_abs":0.,"fit_report_sha256":rsha}))
            self.assertTrue(completed_full(job,root))

    def test_partial_stage_group_is_entirely_quarantined(self):
        with tempfile.TemporaryDirectory() as td:
            work=Path(td); paths=[work/"refit",work/"models/refit",work/"configs/refit_cpu.json"]
            paths[0].mkdir();paths[1].mkdir(parents=True);paths[2].parent.mkdir(exist_ok=True);paths[2].write_text("partial")
            moved=quarantine_existing(paths,work)
            self.assertEqual(len(moved),3);self.assertTrue(all(not p.exists() for p in paths))
            self.assertTrue(all(Path(p).exists() for p in moved))


if __name__ == "__main__": unittest.main()
