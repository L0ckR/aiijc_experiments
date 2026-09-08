import json
import unittest
from pathlib import Path
from scripts.reproduce_stat10_from_raw_r02 import resolve_normalization
from src.data import IMAGENET_MEAN, IMAGENET_STD
class ReplayNormalizationTests(unittest.TestCase):
 def test_actual_full_refit_configs_match_original_resolver(self):
  for name in ('dino','siglip'):
   cfg=json.loads(Path(f'outputs/full_refit/{name}/config.json').read_text())
   actual=resolve_normalization(cfg)
   expected=(list(cfg.get('mean',IMAGENET_MEAN)),list(cfg.get('std',IMAGENET_STD)))
   self.assertEqual(actual,expected)
  self.assertEqual(resolve_normalization(json.loads(Path('outputs/full_refit/dino/config.json').read_text())),(list(IMAGENET_MEAN),list(IMAGENET_STD)))
  self.assertEqual(resolve_normalization(json.loads(Path('outputs/full_refit/siglip/config.json').read_text())),([.5]*3,[.5]*3))
 def test_invalid_std_rejected(self):
  with self.assertRaises(ValueError):resolve_normalization({'std':[0,1,1]})
if __name__=='__main__':unittest.main()
