# Quality pairwise ranking probe

One SigLIP2 frozen encoder / trainable head, no prediction ensemble. Existing
sqrt-positive-weight BCE plus 0.1 times average softplus(negative minus positive)
quality logits. Exact weight-zero controls share architecture, seed, data and
training duration (8 epochs). Thresholds fit on calibration rows only.

| Screen | Seed | Control | Ranking | Delta |
|---|---:|---:|---:|---:|
| Original | 42 | 13.625639 | 13.637052 | +0.011413 |
| Original | 43 | 13.546130 | 13.742340 | +0.196210 |
| Original replication | 44 | 13.647218 | 13.622136 | -0.025082 |
| Original replication | 45 | 13.645471 | 13.749191 | +0.103720 |
| Expanded | 42 | 13.568228 | 13.829932 | +0.261704 |
| Expanded | 43 | 13.973162 | 14.023929 | +0.050767 |

Original four-seed mean improvement: +0.071565. Expanded mean: +0.156235.
Three of four original seeds and both expanded seeds improve. This merits a
further development check but does not establish >16, an independent validation
win, or LB uplift. These are repeatedly reused development screens and expanded
rows overlap original screening data. Expanded training has more objects, not
an independent untouched test set.

Artifacts: siglip_quality_rank01, siglip_quality_rank_control,
siglip_quality_rank_extra, siglip_quality_rank_extra_control,
siglip_quality_rank_expanded, siglip_quality_rank_expanded_control under reports/.
All six jobs completed exit code 0. Three focused tests verify gradient direction,
finite extreme logits, and differentiable zero for batches containing one class.
