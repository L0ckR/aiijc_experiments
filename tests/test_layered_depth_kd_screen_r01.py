import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.train_layered_depth_kd_screen_r01 import (
    FEATURE_NAMES,
    FrozenKDDepthResidual,
    LabelStages,
    SECOND_INDICES,
    arm_depth,
    fit_depth_standardizer,
    probability,
    selected_probability,
    transform_depth,
    validate_depth48,
)


def depth_rows(rows=3):
    value = np.zeros((rows, 48), dtype=np.float64)
    for view in range(6):
        base = 8 * view
        value[:, base] = 0.5
        value[:, base + 1:base + 4] = np.array([-0.2, 0.0, 0.2]) + view * 0.01
        value[:, base + 4] = 0.25
        value[:, base + 5:base + 8] = np.array([0.1, 0.2, 0.3]) + np.arange(rows)[:, None] * 0.01
    return value


class LayeredDepthKDScreenTests(unittest.TestCase):
    def test_feature_contract_and_arm_masks_are_exact(self):
        raw = depth_rows()
        validate_depth48(raw)
        scaled = transform_depth(raw, fit_depth_standardizer(raw))
        zero = arm_depth(scaled, "zero48")
        first = arm_depth(scaled, "first48")
        layered = arm_depth(scaled, "layered48")
        self.assertEqual(len(FEATURE_NAMES), 48)
        self.assertTrue(np.array_equal(zero, np.zeros_like(zero)))
        self.assertTrue(np.array_equal(first[:, SECOND_INDICES], np.zeros((len(raw), len(SECOND_INDICES)), dtype=np.float32)))
        keep = np.setdiff1d(np.arange(48), SECOND_INDICES)
        self.assertTrue(np.array_equal(first[:, keep], layered[:, keep]))
        self.assertTrue(np.array_equal(layered, scaled))

    def test_depth_validation_rejects_invalid_missing_and_quartile_values(self):
        bad = depth_rows()
        bad[0, 5:8] = 0.0  # second layer present but gap quartiles absent
        with self.assertRaises(ValueError):
            validate_depth48(bad)
        bad = depth_rows()
        bad[0, 1], bad[0, 3] = 0.5, -0.5
        with self.assertRaises(ValueError):
            validate_depth48(bad)

    def test_zero_depth_residual_is_exact_frozen_base_even_in_train_mode(self):
        torch.manual_seed(7)
        model = FrozenKDDepthResidual(3)
        self.assertTrue(all(not p.requires_grad for p in model.base.parameters()))
        views = torch.randn(2, 6, 2304)
        geometry = torch.randn(2, 3)
        zero = torch.zeros(2, 48)
        model.train()
        with torch.no_grad():
            expected = model.base.eval()(views, geometry)
            actual = model(views, geometry, zero)
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(np.array_equal(probability(actual.numpy()), probability(expected.numpy())))

    def test_label_stage_guard_rejects_calibration_or_held_early(self):
        stages = LabelStages()
        with self.assertRaises(RuntimeError):
            stages.calibration()
        stages.dev()
        with self.assertRaises(RuntimeError):
            stages.held()
        stages.raw_frozen()
        stages.calibration()
        with self.assertRaises(RuntimeError):
            stages.held()
        stages.recipes_frozen()
        stages.held()
        self.assertEqual(stages.stage, 5)

    def test_zero_input_remains_zero_after_nonzero_residual_updates(self):
        torch.manual_seed(19)
        model = FrozenKDDepthResidual(3)
        optimizer = torch.optim.AdamW(model.residual.parameters(), lr=.01, weight_decay=.1)
        for _ in range(3):
            optimizer.zero_grad()
            (model.residual(torch.randn(7, 48)) - 1).square().mean().backward()
            optimizer.step()
        self.assertGreater(int(torch.count_nonzero(model.residual[2].weight)), 0)
        self.assertTrue(torch.equal(model.residual(torch.zeros(7, 48)), torch.zeros(7, 11)))

    def test_parent_probability_schedule_and_mapping_preserve_zero(self):
        full = np.random.default_rng(21).normal(size=(130, 11)).astype(np.float32)
        saved = full.copy()
        positions = np.array([2, 65, 129])
        selected = full[positions].copy()
        expected = probability(full)[positions]
        self.assertTrue(np.array_equal(selected_probability(selected, full, positions), expected))
        selected[1] += 1
        actual = selected_probability(selected, full, positions)
        self.assertTrue(np.array_equal(actual[[0, 2]], expected[[0, 2]]))
        self.assertTrue((actual[1] > expected[1]).all())
        self.assertTrue(np.array_equal(full, saved))


if __name__ == "__main__":
    unittest.main()
