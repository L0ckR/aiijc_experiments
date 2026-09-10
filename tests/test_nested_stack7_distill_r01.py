import copy
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.train_nested_stack7_distill_r01 import (
    loss_for_arm, manual_meta_probability, mixed_kd_loss, teacher_target_at_temperature,
    validate_teacher_inner_job, validate_teacher_report,
)
from src.nested_seven_contract import validate_plan


class _LR:
    def __init__(self, coefficient, intercept):
        self.coef_ = np.asarray([coefficient], dtype=np.float64)
        self.intercept_ = np.asarray([intercept], dtype=np.float64)
    def predict_proba(self, x):
        p = 1 / (1 + np.exp(-(x @ self.coef_[0] + self.intercept_[0])))
        return np.column_stack([1-p, p])


class DistillationContractTests(unittest.TestCase):
    def test_independent_bernoulli_teacher_preserves_target_order_and_temperature(self):
        oof = np.full((2, 11, 7), .5, dtype=np.float64)
        oof[0, 0, 0], oof[1, 1, 1] = .8, .9
        models = [_LR(np.arange(1, 8), -0.1) for _ in range(11)]
        teacher = manual_meta_probability({"models": models}, oof)
        self.assertGreater(teacher[0, 0], teacher[0, 1])
        self.assertGreater(teacher[1, 1], teacher[1, 0])
        softened = teacher_target_at_temperature(teacher, 2.0)
        self.assertLess(abs(float(softened[0, 0]) - .5), abs(float(teacher[0, 0]) - .5))

    def test_kd_gradient_has_t_squared_scaling_and_hard_zero_weight_parity(self):
        logits = torch.tensor([[.2]], requires_grad=True)
        target = torch.tensor([[1.]])
        teacher = torch.tensor([[.7]])
        bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.]))
        hard = bce(logits, target)
        parity = mixed_kd_loss(logits, target, teacher, bce, 2.0, 1.0, 0.0)
        torch.testing.assert_close(parity, hard, rtol=0, atol=0)
        soft_only = mixed_kd_loss(logits, target, teacher, bce, 2.0, 0.0, 1.0)
        soft_only.backward()
        expected = 2.0 * (torch.sigmoid(logits.detach() / 2.0) - teacher)
        torch.testing.assert_close(logits.grad, expected, rtol=1e-6, atol=1e-6)
        self.assertTrue(torch.isfinite(loss_for_arm(logits.detach(), target, teacher, bce, "stack7_kd", 2.0)))

    def test_actual_inner_job_rejects_mutated_held_fit_id(self):
        root = Path("experiments/ensembles/reports/20260908_nested_seven_producers_r02")
        plan = json.loads((root / "splits.json").read_text()); validate_plan(plan)
        outer = plan["outer_splits"][0]; inner = outer["inner_splits"][0]
        job = json.loads((root / "jobs/o0_i0_siglip_current.json").read_text())
        validate_teacher_inner_job(job, plan, outer, inner, "siglip_current")
        bad = copy.deepcopy(job); bad["fit_ids"] = bad["fit_ids"] + [outer["held_ids"][0]]
        with self.assertRaises(ValueError):
            validate_teacher_inner_job(bad, plan, outer, inner, "siglip_current")

    def test_actual_cpu_report_schema_and_mutation_rejection(self):
        root = Path("experiments/ensembles/reports/20260908_nested_seven_producers_r01")
        job_path = root / "jobs/o0_i0_stat_current.json"; report_path = root / "fits/o0_i0_stat_current/fit_report.json"
        job, report = json.loads(job_path.read_text()), json.loads(report_path.read_text())
        import hashlib
        def digest(path):
            with Path(path).open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()
        entry = {"job_sha256": digest(job_path), "predictions_sha256": report["prediction_sha256"]}
        validate_teacher_report(report, job, entry, "stat_current", 0, 0)
        bad = copy.deepcopy(report); bad["fit_id_sha256"] = "bad"
        with self.assertRaises(ValueError):
            validate_teacher_report(bad, job, entry, "stat_current", 0, 0)


if __name__ == "__main__":
    unittest.main()
