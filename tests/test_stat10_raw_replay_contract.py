import ast
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.reproduce_stat10_from_raw import compare_frames
from src.metrics import enforce_quality_consistency


class Stat10RawReplayContractTests(unittest.TestCase):
    def test_feature_parity_checks_values_and_missingness(self):
        reference=pd.DataFrame({'a':[1.,np.nan],'text':['x','y']},index=['x','y'])
        actual=reference.copy();self.assertTrue(compare_frames(actual,reference)['allclose_1e8'])
        actual.loc['x','a']+=1e-4;self.assertFalse(compare_frames(actual,reference)['allclose_1e8'])
        actual=reference.copy();actual.loc['y','a']=0
        with self.assertRaises(ValueError):compare_frames(actual,reference)

    def test_float64_csv_roundtrip_precedes_separate_block_mix(self):
        columns=['p_'+str(i) for i in range(11)];ids=['a','b']
        sig=np.array([[.99999994]*11,[.123456789]*11],dtype=np.float32);dino=np.array([[.99999988]*11,[.987654321]*11],dtype=np.float32);stat=np.array([[.1]*11,[.9]*11],dtype=np.float64)
        with tempfile.TemporaryDirectory() as directory:
            values=[]
            for name,x in [('sig',sig),('dino',dino),('stat',stat)]:
                p=Path(directory)/(name+'.csv');f=pd.DataFrame(x,columns=columns);f.insert(0,'item_id',ids);f.to_csv(p,index=False);values.append(pd.read_csv(p,dtype={'item_id':str}).set_index('item_id')[columns].to_numpy(np.float64))
        self.assertTrue(all(x.dtype==np.float64 for x in values));s,d,g=values;q=.5*s+.5*d;defects=.45*s[:,:10]+.45*d[:,:10]+.1*g[:,:10]
        self.assertEqual(q.shape,(2,11));self.assertEqual(defects.shape,(2,10));self.assertEqual(enforce_quality_consistency(q,.5,'product').dtype,np.float64)

    def test_packager_copies_transitive_local_imports(self):
        copied={'data','dino_stat_net','frozen_view_head','pretrained_policy','config','features','stat_features','topology','tabular_pipeline','metrics','normal_reflection','reflection_protocol'}
        pending=list(copied);required=set()
        while pending:
            name=pending.pop();tree=ast.parse(Path('src',name+'.py').read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom) and node.module and node.module.startswith('src.'):
                    dependency=node.module.split('.',1)[1];required.add(dependency)
                    if dependency not in copied:pending.append(dependency)
        self.assertLessEqual(required,copied)


if __name__=='__main__':unittest.main()
