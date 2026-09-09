import unittest
import numpy as np
from scripts.analyze_component_own_sphere_associations import FEATURE_NAMES, summarize_component_payload

class Archive(dict):
    @property
    def files(self): return list(self)

class TestComponentSummary(unittest.TestCase):
    def test_available_component_summary_and_overflow(self):
        x=Archive(item_id=np.asarray('x'), group_available=np.array([1]*9,np.uint8), group_visible=np.array([[1,0,0,0,0,0]]*8+[[0]*6],np.uint8), group_mask=np.zeros((9,6,4,4),np.uint8), slot_area_fraction=np.linspace(.1,.9,9), slot_size=np.array([[1.,2.,4.]]*9), object_available=np.asarray(1,np.uint8))
        x['group_mask'][:8,0,0,0]=1
        summary, available=summarize_component_payload(x)
        self.assertTrue(available); self.assertEqual(set(summary),set(FEATURE_NAMES)); self.assertEqual(summary['real_group_count'],9.); self.assertEqual(summary['overflow_present'],1.); self.assertEqual(summary['invisible_group_count'],1.)
    def test_unavailable_requires_zero_payload(self):
        x=Archive(item_id=np.asarray('x'),group_available=np.zeros(9,np.uint8),group_visible=np.zeros((9,6),np.uint8),group_mask=np.zeros((9,6,4,4),np.uint8),slot_area_fraction=np.zeros(9),slot_size=np.zeros((9,3)),object_available=np.asarray(0,np.uint8))
        summary, available=summarize_component_payload(x)
        self.assertFalse(available); self.assertTrue(all(np.isnan(v) for v in summary.values()))

if __name__=='__main__': unittest.main()
