import unittest
import numpy as np

from scripts.extract_component_embeddings_screen import component_descriptors
from scripts.extract_component_own_sphere_screen_v2 import empty_payload


class ComponentDescriptorContract(unittest.TestCase):
    def test_invisible_group_retains_geometry_but_never_encodes_blank_component(self):
        data = empty_payload(224)
        data['object_available'][...] = 1
        data['slot_valid'][:2] = 1
        data['group_available'][:2] = 1
        data['slot_centroid'][1] = [.1, .2, .3]
        data['group_mask'][0, 2, 10:30, 10:30] = 1
        data['group_gray'][0, 2] = 20
        calls = []

        def encode(images):
            calls.append(len(images))
            return np.repeat(images.mean((1, 2, 3))[:, None], 1536, axis=1).astype(np.float32)

        result = component_descriptors(data, np.zeros((6, 1536), np.float16), encode)
        self.assertEqual(calls, [6, 1])
        self.assertTrue(result['slot_valid'][1])
        self.assertFalse(result['visual_valid'][1])
        np.testing.assert_array_equal(result['slot_centroid'][1], [.1, .2, .3])
        self.assertEqual(result['candidate_tokens'][0, 0], 20)
        self.assertFalse(result['candidate_tokens'][1:].any())

    def test_equal_visual_content_produces_exact_matched_tokens(self):
        data = empty_payload(224)
        data['object_available'][...] = 1
        data['slot_valid'][0] = data['group_available'][0] = 1
        data['group_mask'][0, :, :20, :20] = 1
        data['whole_gray'][:] = np.arange(6)[:, None, None]
        data['group_gray'][0] = data['whole_gray']

        def encode(images):
            return np.repeat(images.mean((1, 2, 3))[:, None], 1536, axis=1).astype(np.float32)

        result = component_descriptors(data, np.zeros((6, 1536), np.float16), encode)
        np.testing.assert_array_equal(result['control_tokens'], result['candidate_tokens'])


if __name__ == '__main__':
    unittest.main()
