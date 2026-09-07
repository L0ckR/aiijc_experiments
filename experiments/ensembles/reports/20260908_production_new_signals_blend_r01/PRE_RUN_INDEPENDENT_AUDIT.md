# Independent pre-run audit

Scope: the prepared blend runner at the SHA256 pinned in `experiment.json`. No model metrics were produced in this audit.

## Protocol review

- **Nested boundary:** pass. Each outer partition selects the PAQA quality weight and surface defect weight using fresh inner three-part cross-calibration restricted to `outerfit`. The inner zero-weight baseline is rebuilt using inner-fit calibration and never receives the global crossfit binary. Selected weights and block calibration are then refit on `outerfit` and applied once to `outerheld`.
- **Independent block selection:** pass. Quality chooses among PAQA weights `{0,.05,.10}` using quality F1; defects choose among mean-surface weights `{0,.05,.10}` using support-weighted defect F1. The official score is the sum of those components, so independent maximization is equivalent to ranking the declared 3×3 grid. Exact ties prefer less new-source weight.
- **Fixed arms:** pass. They use the same outer partitions. Unchanged blocks are copied from the exact saved stat10 binary, so calibrating one block cannot perturb the other.
- **Eligibility and ranking:** pass for an exploratory development policy. Eligibility is fixed as positive pooled delta and at least two positive outer-partition deltas. Eligible arms are ranked by the lower bound of the same 1000-draw paired conditional interval, then pooled delta. The zero-head diagnostic is excluded. A nested final recipe with both weights zero is excluded from the strongest-nonzero export.
- **Final refit:** consistent. Nested OOF is completed before the all-3003 selection/refit used for test inference. Fixed arms also receive all-3003 calibration only after crossfit evaluation. This last calibration is a deployment recipe, not another validation score.
- **OOF/full-refit correspondence:** pending the final merged artifact and fail-closed runtime checks. Fold models must train on complementary folds; test models must train on all 8964 rows.

The historical `g766` preprocessing uses a previously fixed global scaler rather than a scaler refit inside each new fold. This inherited preprocessing and prior source exploration make the result development evidence rather than a fully nested representation evaluation.

`optimize_thresholds` stores float32 thresholds and clips them to `[.001,.999]`. A synthetic boundary counterexample exists, but no effect is proven for these candidates. Do not alter the pinned helper because exact stat10 replay depends on it. The post-run audit must report whether any selected threshold equals either clipping bound and inspect tied probabilities at every selected threshold.

## Status of older complementarity conclusions

| Branch | Production comparison status | Remaining limitation / decision |
|---|---|---|
| `strong_complementarity_r01` | Invalid production comparator: stat probabilities enter quality consistency. | Superseded; do not cite its gain against production. |
| `strong_complementarity_r02` | **Still not an exact production comparator.** Executed source SHA `5408cdc9b44f7ef7a88b8e13451b46aadc0989fd8d2f98169b34c435a9eac07c`, lines 38–46, forms the stat-augmented 11-column tensor, replaces only raw quality, then passes that tensor to `enforce_quality_consistency`. | The seven-minus-three-source LR comparison remains an internally matched descriptive contrast, but r02's candidate-minus-`baseline_best` numbers are not verified gains over exact stat10 production. Component OOF histories are also non-nested. |
| `complementarity_submission_r01` | IDs, target order, six r02 calibration vectors, and source hashes were audited. | Its wholesale calibration inherits r02's coupled quality context, plus OOF-to-test estimator mismatch and raw shift. It has no supporting LB result. |
| `complementarity_defects_submission_r01` | The canonical defects-only file exists; quality is copied exactly from the 14.583071 reference and 121 defect cells change. Defect thresholds are not changed by quality reconciliation, so r02's quality-context bug does not directly alter these ten defect bins. | Its local defect-only contrast is still conditional on reused artifacts and it inherits seven-source OOF/test transfer limitations; no LB result. Earlier missing-artifact language was a wrong-path audit and was corrected. |
| `strong_full_oof_stacking_r01` | Its stated baseline uses the old 50/50 quality source with its own defect context, closer to the historical production quality recipe. | It is not a clean independent production recheck: meta fit/cal/eval separation protects only the stacker, while producer training/checkpoint selection can overlap meta-held rows. |
| `full_oof_refit_repair_r01` | Executed source SHA `674678ca5f8bdfc428247f1ab9a497615e6d359c53f60730c4f246ec7b6299b7` fixes stat exclusion from raw quality, adds the historical LR scaler, and makes defect-only quality contribution exactly zero. | Its fixed control uses direct per-label thresholds with **no quality reconciliation**, so it is an explicitly different matched protocol, not an exact stat10 production replay. Base OOF producers remain non-nested; the small defect-only LR gain was not promoted. |

The current runner avoids these comparator errors by requiring exact stat10 zero replay locally and on test, and by using fresh original-fold OOF plus full-refit predictions for new sources. It does not remove historical preprocessing and source-selection caveats.

## Post-run independent replay

1. Verify upstream training IDs are disjoint from each held fold and form its exact complement; verify full checkpoints trained on 8964 rows. Runtime row counts alone do not prove identity exclusion.
2. Recompute stat10 and require exact equality of zero-weight OOF and zero-test outputs to the pinned reference.
3. Recompute all 11 F1 values, quality and weighted-defect contributions, pooled and partition deltas, positive-partition counts, and paired intervals from saved binaries.
4. Verify every inner and outer fit/held split is disjoint and covers its parent exactly; every outer row must be held once.
5. Recompute eligibility and lower-bound ranking. Confirm `submission.csv` matches the selected recipe and `candidate_new_blend.csv` matches an actual nonzero final recipe.
6. Recompute final calibration from saved raw sources. Quality-only arms must leave all defects exact; defect-only arms must leave quality exact.
7. Validate all CSVs: 669 unique IDs, canonical `SUBMISSION_COLUMNS`, binary cells, and reported per-label/cell/object changes. `best_lb_reference.csv` must be byte-identical to SHA256 `6f58e5c92515d34205ae47b29b0d06db74fcc832be4e8aea643e46a462498720`.

Any positive result remains conditional on reused fold0 and historically explored sources. It supports a reviewable test candidate, not an expected leaderboard gain.
