# Adversarial preflight: best available submission

2026-09-10. Read-only review of the root rewrite of `scripts/evaluate_stack7_saved_additions_r01.py` and the registered card. Reviewed runner SHA256: `ee555d337f188a75e9503483bd085ba1782fd630393c37cb2734e33c3449a753`. No ML, calibration run, evaluation, or export was executed by this review. Configuration binding was still in progress. This document is the only written artifact.

**GO for the bounded saved-probability diagnostic, once final config/input binding is complete. No critical shape, array-alias, or bootstrap error was found in the reviewed rewrite.** This is not an independent execution audit or an approval to replace the best CSV on the strength of whichever alternative happens to score highest.

## Source checks

- Ten source arms produce14 candidate alternatives: four KD sources × full11/defects-only plus six DINO defects-only. Original Stack7 and matched cal157 Stack7 are separate controls.
- KD quality uses the complete11-column quality branch, and defects use the separate10-column defect branch. The full11 binary array is copied before the code replaces quality with the final Stack7 bit for defects-only. The two alternatives therefore do not alias accidentally.
- DINO calibration is the157-ID intersection excluded from both model training populations. Both original full-cal Stack7 and a matched cal157 defect-threshold baseline are retained; final Stack7 quality is preserved. This separates added-source effects from calibration-set changes.
- Original unadapted KD probabilities are checked against the saved parent control. Stack7 binaries, full-calibration recipe, and held score must replay exactly.
- Mixtures are saved before calibration labels; recipes/binaries before held scoring. Weight `.2` and seeds42/43 are fixed. The source contains no held-driven weight/target/seed search.
- Bootstrap pairs all methods on the same sampled objects, stratifies by held quality class, and recomputes defect supports inside every resample. It estimates uncertainty conditional on the reused fixed outer0 models/predictions, not pooled3outer or new-LB uncertainty.

One narrow binding item remains: the loader checks shapes of `o0_stack7_cal_q/d` and `o0_stack7_held_q/d`, but does not itself compare dedicated IDs for these arrays with `cal/held`; global `item_id` aligns only the saved baseline binary matrix. The root-produced snapshot or its immutable source manifest must bind those four arrays to the exact split order. The existing independent lineage check can cover this; a new large audit or model replay is not requested. Similarly, final config must pin the exact declared four KD/six DINO branch identities, source files and runner; checking only ten unique names is not semantic source provenance.

## Focused decision rule for the delivered CSV

1. **Choose the primary KD contrast before execution.** My recommendation is adapted-KD **all-ten defects-only**, because positive defect estimates were present in both source seeds and this preserves current quality. Full11 remains explicitly secondary. If root chooses full11 as primary instead, record that before results; do not select between these families by held score. Both source seeds must be reported, and any eventual export seed/combination must also be fixed before seeing outcomes, rather than choosing the better seed.
2. The primary family must show positive additions to **actual original Stack7** in both seeds and positive adapted-minus-unadapted matched effects in both seeds. A win only over a degraded control is insufficient. Treat wholly positive conditional intervals against actual Stack7 as stronger incremental evidence; mixed signs or intervals spanning zero do not justify calling another CSV the best available based on this one reused screen.
3. DINO remains diagnostic regardless of the largest printed score. Cal157, plus only one reused held fold, cannot justify automatic promotion. A gain against recalibrated cal157 Stack7 with a loss against original Stack7 is specifically not a production gain. The depth/duration parent comparisons are useful attribution controls, not substitutes for the actual baseline.
4. Even strong fixed KD screen evidence does not itself create a valid replacement submission. The chosen concrete inference/calibration chain must have a verified669-row export with exact source IDs, columns and calibration lineage. Do not extrapolate an outer0 subset model into an unexecuted full-refit recipe or invent test probabilities. This is an existing export requirement, not a request to start long new training.
5. If this bounded check does not produce strong, prespecified incremental evidence plus a complete audited export, finish by delivering the existing best file. Do not launch a rescue search among14 alternatives, combine whichever defects improved, or append new expensive branches.

## Current best artifact

The physical SHA256 of the existing669-row CSV was independently read in this review sequence: `b158856d899c637cff7728d6ef8c53b9941af14b670ada1d134fb4ab3a33dab3`. It is the previously audited full8964-refit Stack7 submission associated with user-reported LB14.59367. Its original path is `experiments/ensembles/reports/20260909_stack7_full_refit_r01/submission.csv`. An exact copy into the new delivery run is a re-export of this model, not a new improvement; retain the same hash and description.

No evidence available before the new screen supports calling another CSV better. The user request can be completed with this best audited artifact if the fixed additions fail to justify replacement.
