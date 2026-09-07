import unittest
import numpy as np
import pandas as pd
from scripts.infer_dino_fold12_test import geometry_for


class SavedGeometryContract(unittest.TestCase):
    def test_saved_scaler_and_id_column_order(self):
        frame=pd.DataFrame({'a':[1.,np.nan], 'b':[20.,4.], 'log_faces':[0.,0.]},index=['x','y'])
        saved={'stat_columns':['b','a'],'stat_median':np.array([0.,3.]),'stat_mean':np.array([2.,1.]),'stat_std':np.array([2.,2.])}
        got=geometry_for(frame,['y','x'],saved)
        self.assertEqual(got.item_id.tolist(),['y','x'])
        self.assertEqual(got.columns.tolist(),['item_id','b','a'])
        np.testing.assert_allclose(got[['b','a']].to_numpy(),[[1.,1.],[9.,0.]])

    def test_saved_scaler_clip(self):
        frame=pd.DataFrame({'a':[1000.], 'log_faces':[0.]},index=['x']);saved={'stat_columns':['a'],'stat_median':np.array([0.]),'stat_mean':np.array([0.]),'stat_std':np.array([1.])}
        self.assertEqual(geometry_for(frame,['x'],saved).a.iloc[0],10.)
