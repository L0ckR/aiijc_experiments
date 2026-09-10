import unittest
import torch
import json
from scripts.nested_seven_gpu_producer_v2 import ids_hash as canonical_ids_hash

from src.component_semantic_global_head import ComponentSemanticGlobalHead
from scripts.train_component_semantic_global_r02 import arguments, comparison_rows, merge_npz_payload


class ComponentSemanticGlobalHeadTest(unittest.TestCase):
    def test_dimensions_and_zero_part_preserves_global_input(self):
        torch.manual_seed(7)
        model = ComponentSemanticGlobalHead()
        global_views = torch.randn(2, 6, 3840)
        parts = torch.randn(2, 9, 1536)
        geometry = torch.randn(2, 766)
        relation = torch.randn(2, 9, 15)
        slots = torch.ones(2, 9, dtype=torch.bool)
        visual = torch.ones(2, 9, dtype=torch.bool)
        model.eval()
        out = model(global_views, parts, geometry, relation, slots, visual)
        self.assertEqual(tuple(out.shape), (2, 11))
        zero = model(global_views, torch.zeros_like(parts), geometry, relation, slots, visual)
        repeated = model(global_views, torch.zeros_like(parts), geometry, relation, slots, visual)
        changed = global_views.clone(); changed[:, :, 0] += 5
        changed_global = model(changed, torch.zeros_like(parts), geometry, relation, slots, visual)
        self.assertTrue(torch.equal(zero, repeated))
        self.assertFalse(torch.equal(zero, changed_global))

    def test_zero_argument_retains_nonvisual_inputs(self):
        tensors = {'global': torch.ones(2, 6, 3840), 'zero': torch.zeros(2, 9, 1536), 'whole': torch.ones(2, 9, 1536), 'part': torch.ones(2, 9, 1536) * 2, 'geometry': torch.ones(2, 766), 'relation': torch.ones(2, 9, 15), 'slot_valid': torch.ones(2, 9, dtype=torch.bool), 'visual_valid': torch.ones(2, 9, dtype=torch.bool)}
        values = arguments(tensors, 'zero', torch.tensor([1]))
        self.assertTrue(torch.equal(values[0], tensors['global'][[1]]))
        self.assertTrue(torch.equal(values[1], tensors['zero'][[1]]))
        self.assertTrue(torch.equal(values[3], tensors['relation'][[1]]))
        self.assertTrue(torch.equal(values[4], tensors['slot_valid'][[1]]))

    def test_result_comparison_and_npz_payload_serialization(self):
        score = lambda value: {'score': {'score': value, 'quality_f1': value / 10, 'artefacts_f1': value / 20}}
        rows = comparison_rows({(42, 'part'): score(15.0), (42, 'whole'): score(14.0), (42, 'zero'): score(13.5)}, [42])
        self.assertEqual(rows[0]['score_delta'], 1.0)
        item = torch.tensor([1, 2]).numpy(); payload = merge_npz_payload({'item_id': item, 'raw': item}, {'item_id': item.copy(), 'binary': item})
        self.assertEqual(set(payload), {'item_id', 'raw', 'binary'})
        with self.assertRaises(ValueError): merge_npz_payload({'item_id': item}, {'item_id': item + 1})

    def test_canonical_id_hash_matches_saved_scaler(self):
        with open('experiments/siglip/reports/siglip_quality_rank_control/manifest.json') as stream:
            train = json.load(stream)['parts']['train']['ids']
        with open('experiments/dino/reports/20260910_dino_dense_depth_screen_r01/preprocessing.json') as stream:
            scaler = json.load(stream)
        from scripts.train_component_semantic_global_r02 import ids_hash
        self.assertEqual(ids_hash(train), canonical_ids_hash(train))
        self.assertEqual(ids_hash(train), scaler['fit_ids_sha256'])

    def test_rejects_visible_without_slot(self):
        model = ComponentSemanticGlobalHead()
        args = [torch.zeros(1, 6, 3840), torch.zeros(1, 9, 1536), torch.zeros(1, 766), torch.zeros(1, 9, 15), torch.zeros(1, 9, dtype=torch.bool), torch.ones(1, 9, dtype=torch.bool)]
        with self.assertRaises(ValueError):
            model(*args)


if __name__ == "__main__":
    unittest.main()
