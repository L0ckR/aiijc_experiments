import unittest
from pathlib import Path
import tempfile
import json
import torch
from scripts.evaluate_pointnext_frozen_extended5890_r01 import required_point_paths, predict, freeze_manifest, sha
class PointNeXtFrozenExtendedTest(unittest.TestCase):
 def test_point_paths_keep_csv_json_suffixes(self):
  paths=required_point_paths(Path('/tmp/x'));self.assertIn('/tmp/x/ids.csv',paths);self.assertIn('/tmp/x/complete.json',paths);self.assertNotIn('/tmp/x/ids.csv.npy',paths)
 def test_b64_contract_is_fixed(self):
  class Recorder(torch.nn.Module):
   def __init__(self):super().__init__();self.batches=[]
   def forward(self,*args):
    self.batches.append(len(args[0]));return args[0][:,:11]
  model=Recorder();t={k:torch.zeros(129,11) for k in ('views','geometry','mean','local','xyz','global','mask')}
  actual=predict(model,t,'local')
  self.assertEqual(model.batches,[64,64,1]);self.assertEqual(actual.shape,(129,11))
 def test_freeze_manifest_hashes_existing_prediction_files(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp);names=('raw_all_six_before_labels.npz','binaries_all_six_before_labels.npz','frozen_records_before_labels.json')
   for name in names:(out/name).write_bytes(name.encode())
   config=out/'config.json';config.write_text('{}');prep=out/'prep.json';prep.write_text('{}');recipes=out/'recipes.json';recipes.write_text('[]')
   result=freeze_manifest(out,['sample'],[],{'source_preprocessing':str(prep),'source_recipes':str(recipes)},config)
   self.assertEqual(result['stage'],'all_predictions_before_targets')
   self.assertEqual(result['files_sha256'],{name:sha(out/name) for name in names})
   self.assertEqual(json.loads((out/'prediction_complete_before_labels.json').read_text()),result)
if __name__=='__main__':unittest.main()
