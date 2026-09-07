import unittest
from src.pretrained_policy import require_open_weights

class LicensePolicyTest(unittest.TestCase):
    def test_exact_approved_and_unreviewed_checkpoints(self):
        self.assertEqual(require_open_weights('convnext_large.fb_in22k_ft_in1k_384'),'Apache-2.0')
        self.assertEqual(require_open_weights('samvit_base_patch16.sa1b'),'Apache-2.0')
        self.assertEqual(require_open_weights('vit_large_patch14_reg4_dinov2.lvd142m'),'Apache-2.0')
        self.assertEqual(require_open_weights('vit_so400m_patch16_siglip_384.v2_webli'),'Apache-2.0')
        self.assertEqual(require_open_weights('OpenShape/openshape-pointbert-no-lvis'),'MIT')
        for name in ['vit_large_patch16_dinov3.lvd1689m','unknown-model']:
            with self.assertRaises(ValueError):require_open_weights(name)
