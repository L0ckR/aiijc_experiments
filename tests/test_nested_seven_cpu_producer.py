import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import tempfile
from scripts.nested_seven_cpu_producer import prepare_fit_predict, require_job, label_frame

class NestedCpuIsolationTests(unittest.TestCase):
    def test_job_rejects_fit_predict_overlap(self):
        master = {"enabled_sources": ["stat_current"]}
        job = {"id":"x","source":"stat_current","outer":0,"inner":0,"role":"inner","fit_ids":["a"],"predict_ids":["a"],"seed":42,"output_dir":"o","checkpoint_dir":"c"}
        with self.assertRaisesRegex(ValueError, "overlap"):
            require_job(master, job)

    def test_fit_only_cleaner_ignores_predict_values_for_schema(self):
        frame = pd.DataFrame({"a":[1.,2.,3.,4.],"dup":[1.,2.,30.,40.],"fit_constant":[5.,5.,9.,10.]},index=["f1","f2","p1","p2"])
        fit,pred,cleaner=prepare_fit_predict(frame,["f1","f2"],["p1","p2"])
        self.assertEqual(cleaner.columns,["a"])
        self.assertEqual(list(fit.columns),["a"]); self.assertEqual(list(pred.columns),["a"])

    def test_label_loader_returns_only_fit_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "labels.csv"
            pd.DataFrame({"item_id":["fit","predict"], **{f"OUTPUT:{x}":[0,1] for x in ["abstract","artifacts","intersection","lowpoly","noisy","open","partial","scale","set","simple","quality"]}}).to_csv(path,index=False)
            returned = label_frame({"labels":str(path)}, ["fit"])
            self.assertEqual(returned.index.tolist(), ["fit"])
            self.assertEqual(returned.shape, (1,11))

if __name__ == '__main__':
    unittest.main()
