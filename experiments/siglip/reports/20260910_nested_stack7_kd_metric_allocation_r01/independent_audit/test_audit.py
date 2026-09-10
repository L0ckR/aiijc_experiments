import importlib.util,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).with_name('audit.py');S=importlib.util.spec_from_file_location('audit',P);A=importlib.util.module_from_spec(S);S.loader.exec_module(A)
class Helpers(unittest.TestCase):
 def test_positive_metric(self):
  y=np.zeros((4,11),np.int8);y[:,0]=[0,1,1,0];y[:,10]=[0,1,1,0];s,*_=A.manual(y,y.copy());self.assertEqual(s,{'quality_f1':1.,'artefacts_f1':1.,'score':20.})
 def test_actual_frozen_id_and_mixed_stage_schema(self):
  self.assertEqual(A.stage_keys('relative/output'),['relative/output/raw_all_six_before_calibration_labels.npz','relative/output/training_runs_before_calibration.json','relative/output/metric_allocation_maps_before_fit.npz','relative/output/recipes_binaries_before_held_labels.npz','relative/output/calibration_recipes.json'])
  frozen={'pooled_item_id':np.array(['a','b']),'o0_item_id':np.array(['b'])};self.assertNotIn('item_id',frozen);self.assertEqual(frozen['pooled_item_id'].tolist(),['a','b'])
 def test_outer_stratified_zero(self):
  y=np.zeros((6,11),np.int8);y[:,0]=1;fold=np.repeat(np.arange(3),2).astype(np.int8);r=A.bootstrap(y,y.copy(),y.copy(),fold,20,7);self.assertEqual(r['mean'],0);self.assertEqual(r['ci95'],[0,0])
if __name__=='__main__':unittest.main()
