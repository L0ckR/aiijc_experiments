import unittest
import numpy as np
from scripts.train_component_context_screen import relation_tensor


class RelationContract(unittest.TestCase):
    def test_original_relations_survive_invisible_group_and_padding_is_zero(self):
        value = {'slot_centroid': np.ones((9, 3)) * 2, 'slot_size': np.ones((9, 3)) * 3,
                 'slot_area_fraction': np.ones(9) * .4, 'occupancy': np.ones((9, 6)) * .5,
                 'slot_valid': np.array([1, 1, 0, 0, 0, 0, 0, 0, 0], bool),
                 'visual_valid': np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], bool)}
        value['occupancy'][1] = 0
        relation = relation_tensor(value)
        self.assertEqual(relation.shape, (9, 15))
        np.testing.assert_array_equal(relation[1, :3], [2, 2, 2])
        np.testing.assert_array_equal(relation[1, 3:6], [3, 3, 3])
        np.testing.assert_array_equal(relation[1, 13:], [1, 0])
        self.assertFalse(relation[2:].any())

    def test_visible_but_nonexistent_group_is_rejected(self):
        value = {'slot_centroid': np.zeros((9, 3)), 'slot_size': np.zeros((9, 3)),
                 'slot_area_fraction': np.zeros(9), 'occupancy': np.zeros((9, 6)),
                 'slot_valid': np.zeros(9, bool), 'visual_valid': np.ones(9, bool)}
        with self.assertRaises(ValueError):
            relation_tensor(value)


if __name__ == '__main__':
    unittest.main()
