import unittest
import torch
from scripts.screen_feature_ideas import select_training_views


class ViewSamplingTest(unittest.TestCase):
    def test_reproducible_unique_views_and_unchanged_full_control(self):
        x=torch.arange(24).reshape(2,6,2)
        a=select_training_views(x,4,torch.Generator().manual_seed(42))
        b=select_training_views(x,4,torch.Generator().manual_seed(42))
        torch.testing.assert_close(a,b)
        self.assertEqual(a.shape,(2,4,2))
        self.assertEqual(len(torch.unique(a[0,:,0])),4)
        torch.testing.assert_close(a[1]-a[0],torch.full_like(a[0],12))
        self.assertIs(select_training_views(x,6,torch.Generator()),x)
        with self.assertRaises(ValueError):select_training_views(x,1,torch.Generator())
