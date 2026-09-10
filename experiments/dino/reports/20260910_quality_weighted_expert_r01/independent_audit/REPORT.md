# Independent quality-weight audit

**Status: PASS.** All six checkpoint records, calibration thresholds, saved binaries, AP/F1/confusions, train-only neighbor indices, weight budgets, and paired initialization/order hashes replayed exactly. Every spliced result preserves the original depth4 model's ten defect binaries.

The primary weighting deltas are quality-only challenge-score points versus the matched uniform head:

- Seed 42: `good_x2` −0.159011, conditional 95% CI [−0.583837, 0.247606]; `rare_good` +0.013111, CI [−0.121880, 0.157554].
- Seed 43: `good_x2` −0.081407, CI [−0.291524, 0.130128]; `rare_good` −0.292791, CI [−0.538379, −0.058585].

The historical depth4 DINO quality binary is a secondary external control with different training. Uniform improves its quality contribution by +0.414201 for seed 42 and +0.360713 for seed 43; those differences do not isolate sample weighting.

The weighting intervention is not stably positive across seeds. Confidence intervals are conditional paired bootstraps over the reused screen and do not turn the two seeds into independent datasets.
