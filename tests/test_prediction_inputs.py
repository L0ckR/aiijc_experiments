import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.prediction_inputs import read_prediction_inputs


def make_tree(root, ids=('b','a')):
    data=root/'data';resolved=data/'AIC_data';images=resolved/'test';images.mkdir(parents=True)
    pd.DataFrame({'item_id':ids}).to_csv(data/'test.csv',index=False)
    pd.DataFrame({'item_id':ids,'g':[1,2]}).to_csv(resolved/'test_features.csv',index=False)
    for item_id in ids:(images/f'{item_id}.png').write_bytes(b'png')
    return data,resolved,images


class PredictionInputTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.data,self.resolved,self.images=make_tree(self.root)
    def tearDown(self):self.temp.cleanup()

    def test_valid_inputs_preserve_historical_sorted_image_order(self):
        frame,index,geometry=read_prediction_inputs(self.data,self.resolved)
        self.assertEqual(frame.item_id.tolist(),['a','b'])
        self.assertEqual(list(index),['b','a'])
        self.assertEqual(geometry.item_id.tolist(),['a','b'])
        self.assertEqual(geometry.g.tolist(),[2,1])

    def test_conflicting_defaults_and_override(self):
        pd.DataFrame({'item_id':['different']}).to_csv(self.resolved/'test.csv',index=False)
        with self.assertRaises(ValueError):read_prediction_inputs(self.data,self.resolved)
        override=self.root/'override.csv';pd.DataFrame({'item_id':['b','a']}).to_csv(override,index=False)
        frame,_,_=read_prediction_inputs(self.data,self.resolved,override)
        self.assertEqual(frame.item_id.tolist(),['a','b'])

    def test_missing_duplicate_and_malformed_ids_fail(self):
        (self.images/'b.png').unlink()
        with self.assertRaises(ValueError):read_prediction_inputs(self.data,self.resolved)
        (self.images/'b.png').write_bytes(b'png');nested=self.images/'nested';nested.mkdir();(nested/'a.png').write_bytes(b'png')
        with self.assertRaises(ValueError):read_prediction_inputs(self.data,self.resolved)
        (nested/'a.png').unlink();pd.DataFrame({'wrong':['a']}).to_csv(self.data/'test.csv',index=False)
        with self.assertRaises(ValueError):read_prediction_inputs(self.data,self.resolved)
        self.data.joinpath('test.csv').write_text('item_id,item_id\na,a\n')
        with self.assertRaises(ValueError):read_prediction_inputs(self.data,self.resolved)
        pd.DataFrame({'item_id':['a','   ']}).to_csv(self.data/'test.csv',index=False)
        with self.assertRaises(ValueError):read_prediction_inputs(self.data,self.resolved)

    def test_geometry_requires_exact_unique_coverage(self):
        pd.DataFrame({'item_id':['a','a'],'g':[1,2]}).to_csv(self.resolved/'test_features.csv',index=False)
        with self.assertRaises(ValueError):read_prediction_inputs(self.data,self.resolved)
        pd.DataFrame({'item_id':['a'],'g':[1]}).to_csv(self.resolved/'test_features.csv',index=False)
        with self.assertRaises(ValueError):read_prediction_inputs(self.data,self.resolved)
        self.resolved.joinpath('test_features.csv').write_text('item_id,item_id\na,a\n')
        with self.assertRaises(ValueError):read_prediction_inputs(self.data,self.resolved)


if __name__=='__main__':unittest.main()
