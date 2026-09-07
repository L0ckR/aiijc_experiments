# Independent post-run comparison audit

This audit replays only saved predictions and saved choices. It performs no refit, threshold search, or model selection.

The production reference replays exactly at **14.389712622909837**. Its quality predictions match the actual `stat10` production output in every audited arm. Outputs outside the selected defect labels are also unchanged. For every saved cross-fit record, fit and held IDs are disjoint, their union is the full evaluation index, and each held row is covered exactly once. Final recorded source hashes remain unchanged; the F1 runner hash is `5574a1c97e6f0f2ee3fb8246d9e75d5fba4fae445bc93ee369577eb57ecc8aa2`.

Saved-score replay and per-label contribution sums agree within floating-point tolerance:

| Method | Saved arm | Score delta vs production |
|---|---|---:|
| Soft blend | all 3, text seed 42, weight 0.1 | -0.016127008 |
| Soft blend | all 3, text seed 42, weight 0.25 | -0.020409953 |
| Soft blend | all 3, text seed 43, weight 0.1 | -0.004009863 |
| Soft blend | all 3, text seed 43, weight 0.25 | -0.027653751 |
| BCE learned weights | simplex3 | -0.034327389 |
| BCE learned weights | simplex4, text seed 42 | -0.031427334 |
| BCE learned weights | simplex4, text seed 43 | -0.048599842 |
| F1 learned weights | simplex3 | -0.063353235 |
| F1 learned weights | simplex4, text seed 42 | -0.059417983 |
| F1 learned weights | simplex4, text seed 43 | -0.054806051 |

For each soft-blend recipe, the all-three-label delta equals the sum of the three corresponding single-label deltas (maximum absolute discrepancy `5.33e-15`). The independently replayed 1,000 bootstrap draws and stored quantiles match exactly. This supports rejecting the whole soft-blend arms while retaining one limited clue: `OUTPUT:set` at weight 0.1 contributes **+0.005379729** for both text seeds. This is a reused-fold, post-run clue and is not independent evidence for promotion.

The coefficient fits were substantive rather than no-op controls. BCE simplex3 changed 30/30 label-fold fits; BCE simplex4 changed 9/9 for each text seed. F1 simplex3 changed 29/30 fits, with one fit selecting the registered fixed baseline; F1 simplex4 changed 9/9 for each text seed. The negative pooled results therefore reflect evaluated fitted coefficients, not silent retention of all original weights.

Machine-readable assertions, exact source hashes, per-record replay errors, coefficient distances, decomposition values, and bootstrap parity are in `post_run_comparison_audit.json`.
