import csv,hashlib,json,tempfile,unittest,io,contextlib
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
from scripts.single19_colab_fast_core import select_subset,verify_bundle,claim

class FastTests(unittest.TestCase):
    def fixture(self,root):
        (root/'data/AIC_data').mkdir(parents=True);(root/'models').mkdir()
        (root/'data/AIC_data/train.csv').write_text('item_id\na\nb\nc\nd\n')
        (root/'models/folds.csv').write_text('item_id,fold\na,0\nb,1\nc,2\nd,0\n')
        entries=[{'id':i,'sha256':'0'*64,'offset':n*10,'size':10} for n,i in enumerate('abcd')]
        (root/'png_ranges.json').write_text(json.dumps(entries));return entries
    def test_subset_original_order_no_validation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            ids,_=select_subset(root,expected=(4,2,2));self.assertEqual(ids,['b','c'])
    def test_duplicates_missing_and_wrong_split_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);entries=self.fixture(root)
            (root/'png_ranges.json').write_text(json.dumps(entries+[entries[0]]))
            with self.assertRaises(ValueError):select_subset(root,expected=(4,2,2))
            (root/'png_ranges.json').write_text(json.dumps(entries))
            (root/'models/folds.csv').write_text('item_id,fold\na,0\nb,0\nc,2\nd,0\n')
            with self.assertRaises(ValueError):select_subset(root,expected=(4,2,2))
    def test_duplicate_dispatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with claim(d) as f:f.write('1')
            with self.assertRaises(FileExistsError):claim(d)
    def test_cli_failure_output_is_redacted(self):
        from scripts.single19_colab_fast_stage import safe_run
        output=io.StringIO()
        result=SimpleNamespace(returncode=1,stdout='url?colab-runtime-proxy-token=SECRET&other=x',stderr='')
        with patch('scripts.single19_colab_fast_stage.subprocess.run',return_value=result),contextlib.redirect_stdout(output):
            with self.assertRaises(RuntimeError):safe_run(['colab','upload'])
        self.assertNotIn('SECRET',output.getvalue());self.assertIn('REDACTED',output.getvalue())
    def test_manifest_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'data.txt').write_text('original')
            m={'training_folds':[1,2],'validation_fold':0,'training_rows':5961,'validation_rows':3003,'full_refit':False,'sha256':{'data.txt':hashlib.sha256(b'original').hexdigest()}}
            (root/'bundle_manifest.json').write_text(json.dumps(m));verify_bundle(root)
            (root/'data.txt').write_text('changed')
            with self.assertRaises(ValueError):verify_bundle(root)
if __name__=='__main__':unittest.main()
