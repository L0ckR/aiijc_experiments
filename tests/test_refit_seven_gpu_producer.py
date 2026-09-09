import json,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.refit_seven_gpu_producer import validate_refit_job,fit_geometry_frame,joined_geometry,ids_hash,validated_accumulation_divisor,require_fresh_directory
from scripts.replay_refit_seven_gpu import transform_saved
from src.precision_contract import training_precision_contract

class RefitContracts(unittest.TestCase):
    def test_exact_full_ids_and_disjoint_test(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);pd.DataFrame({'item_id':['a','b']}).to_csv(p/'train.csv',index=False);pd.DataFrame({'item_id':['x']}).to_csv(p/'test.csv',index=False)
            cfg=dict(labels=str(p/'train.csv'),test_ids=str(p/'test.csv'),expected_train_rows=2,expected_test_rows=1,precision_contract=training_precision_contract())
            job=dict(fit_ids=['a','b'],predict_ids=['x'],fit_ids_sha256=ids_hash(['a','b']),predict_ids_sha256=ids_hash(['x']),seed=42)
            self.assertEqual(validate_refit_job(cfg,job),(['a','b'],['x']))
            for bad in [dict(job,fit_ids=['a']),dict(job,predict_ids=['b']),dict(job,seed=43),dict(job,fit_ids=['b','a'])]:
                with self.assertRaises(ValueError):validate_refit_job(cfg,bad)

    def test_scaler_fit_train_only_and_saved_replay(self):
        f=pd.DataFrame({'a':[0.,2.,1e9],'constant_fit':[3.,3.,4.],'missing':[1.,np.nan,np.nan]},index=['a','b','x'])
        values,state=fit_geometry_frame(f,['a','b'],['x'],'all_cleaned_fit_only')
        self.assertNotIn('constant_fit',state['columns']);self.assertEqual(state['mean'][0],1.)
        np.testing.assert_array_equal(transform_saved(f.loc[['x']],state),values[2:])
        self.assertEqual(values[2,0],10.)

    def test_join_rejects_mismatched_schema_and_missing_test(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);pd.DataFrame({'item_id':['a'],'f':[1.]}).to_csv(root/'train_features.csv',index=False)
            pd.DataFrame({'item_id':['x'],'f':[2.]}).to_csv(root/'test_features.csv',index=False)
            self.assertEqual(joined_geometry(root,['a'],['x'],'raw87_zero_fill').index.tolist(),['a','x'])
            pd.DataFrame({'item_id':['x'],'other':[2.]}).to_csv(root/'test_features.csv',index=False)
            with self.assertRaises(ValueError):joined_geometry(root,['a'],['x'],'raw87_zero_fill')
            pd.DataFrame({'item_id':['missing'],'f':[2.]}).to_csv(root/'test_features.csv',index=False)
            with self.assertRaises(ValueError):joined_geometry(root,['a'],['x'],'raw87_zero_fill')

    def test_validated_tail_mathematics_not_silently_v2(self):
        self.assertEqual(validated_accumulation_divisor('convnext',2240,2241,2),2)
        self.assertEqual(validated_accumulation_divisor('partial_vit',2240,2241,2),1)
        self.assertEqual(validated_accumulation_divisor('partial_vit',2239,2241,2),2)
        self.assertEqual(validated_accumulation_divisor('convnext',1120,1121,1),1)

    def test_nonempty_output_rejected_without_modification(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);require_fresh_directory(p);(p/'evidence').write_text('keep')
            with self.assertRaises(FileExistsError):require_fresh_directory(p)
            self.assertEqual((p/'evidence').read_text(),'keep')

if __name__=='__main__':unittest.main()
