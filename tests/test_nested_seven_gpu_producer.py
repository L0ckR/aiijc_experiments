import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.nested_seven_gpu_producer import validate_ids, prepare_geometry, read_fit_labels, ids_hash
from src.config import TARGET_COLUMNS
from src.nested_seven_contract import ids_sha256

class GPUProducerGuards(unittest.TestCase):
    def test_fit_and_prediction_disjoint_and_hash_contract(self):
        validate_ids(['a','b'],['c'])
        for fit,pred in [(['a'],['a']),(['a','a'],['c']),([],['c'])]:
            with self.assertRaises(ValueError): validate_ids(fit,pred)
        self.assertEqual(ids_hash(['a','b']),ids_sha256(['a','b']))

    def test_prediction_labels_never_converted_or_used(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'labels.csv'
            frame=pd.DataFrame({'item_id':['train','held'],**{c:[1,'not-a-label'] for c in TARGET_COLUMNS}})
            frame.to_csv(p,index=False)
            np.testing.assert_array_equal(read_fit_labels(p,['train']),np.ones((1,11),np.float32))

    def test_scaler_only_fit_rows_and_historical_zero_imputation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            pd.DataFrame({'item_id':['a','b','c'],'x':[0.,2.,1e8],'y':[np.nan,4.,1e9]}).to_csv(p/'train_features.csv',index=False)
            g,s=prepare_geometry(p,['a','b'],['c'],'raw87_zero_fill')
            np.testing.assert_array_equal(s['mean'],[1.,2.])
            np.testing.assert_array_equal(s['std'],[1.,2.])
            np.testing.assert_array_equal(g[:2],[[-1,-1],[1,1]])
            self.assertEqual(s['fit_ids_sha256'],ids_sha256(['a','b']))

    def test_all_geometry_cleaner_ignores_held_variability(self):
        frame=pd.DataFrame({'log_faces':[1.,2.,3.],'x':[0.,2.,1e9],'fit_constant':[7.,7.,8.],'duplicate':[0.,2.,1e9]},index=['a','b','c'])
        with patch('scripts.nested_seven_gpu_producer.assemble',return_value=(frame,{},None)):
            g,s=prepare_geometry(Path('.'),['a','b'],['c'],'all_cleaned_fit_only')
        self.assertNotIn('fit_constant',s['columns'])
        self.assertNotIn('duplicate',s['columns'])
        np.testing.assert_array_equal(s['mean'],[1.5,1.])
        np.testing.assert_array_equal(g[:2],[[-1.,-1.],[1.,1.]])
        self.assertEqual(g[2,1],10.)

if __name__=='__main__': unittest.main()
