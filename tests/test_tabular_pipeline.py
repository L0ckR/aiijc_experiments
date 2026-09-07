import unittest
import numpy as np
import pandas as pd
from src.tabular_pipeline import FeatureCleaner,cleaned_geometry
from scripts.audit_stat_outliers import iqr_excess


class CleanerTest(unittest.TestCase):
    def test_zero_iqr_is_not_an_enormous_standardized_outlier(self):
        x=np.zeros((20,1));x[-1]=1
        excess,lo,variable=iqr_excess(x)
        self.assertFalse(variable[0])
        self.assertTrue(np.isfinite(excess).all())
        self.assertEqual(excess.max(),0.)

    def test_fit_only_constants_duplicates_and_missing(self):
        train=pd.DataFrame({'a':[1.,2.,np.inf],'duplicate':[1.,2.,np.inf],
                            'constant':[0,0,0],'all_missing':[np.nan]*3})
        cleaner=FeatureCleaner().fit(train)
        self.assertEqual(cleaner.columns,['a'])
        test=train.copy();test['constant']=[1,2,3]
        self.assertEqual(list(cleaner.transform(test)),['a'])
        self.assertTrue(np.isnan(cleaner.transform(test).a.iloc[-1]))

    def test_mask_sampled_topology_not_small_mesh(self):
        frame=pd.DataFrame({'log_faces':np.log1p([100,120001]),'boundary_edge_ratio':[.1,.9]})
        result=cleaned_geometry(frame)
        self.assertEqual(result.boundary_edge_ratio.iloc[0],.1)
        self.assertTrue(np.isnan(result.boundary_edge_ratio.iloc[1]))
        self.assertEqual(frame.boundary_edge_ratio.iloc[1],.9)
