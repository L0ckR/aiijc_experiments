# Profile control outcome and next allocation

2026-09-10. Documentation-only interpretation of completed primary results and audit. No training, inference, new held metrics, threshold selection or source changes.

**Decision: preserve the original KD gain and move the next bounded model experiment toward matched adaptation of the SigLIP student's backbone with the existing teacher. The profile control supports object-specific teacher correspondence under this fixed loss; it does not justify a more expensive teacher rebuild or another loss-parameter sweep.**

The control result is `experiments/siglip/reports/20260910_nested_stack7_kd_profile_control_r01/output/results.json`, SHA `1b08f63025481bae37c857b201dcecec98375f235a845ebbb88af399935c8a60`. Its independent audit was initially running when this task was assigned, but has now completed: `independent_audit/results.json` reports **passed**, all six raw and binary replays exact and profile maps exact; SHA `29076eb833b77c573550defef7303a9d706845fb0c2081a992c0d229f46075e3`. This review read those artifacts and did not rerun the verifier.

| Training seed | Hard | True KD | Profile-permuted KD | True KD − hard | True KD − permuted |
|---|---:|---:|---:|---:|---:|
| 42 | 13.273136 | 13.921632 | 13.110692 | +0.648496 | +0.810939 |
| 43 | 13.361169 | 13.865476 | 13.264848 | +0.504307 | +0.600628 |

The profile permutation affected **98.0–98.4%** of dev rows, including all good objects; only singleton profiles were unchanged. Thus it is a substantial correspondence intervention, not a nearly identical teacher control. True KD wins the total score and both metric blocks in all six outer×seed comparisons. Reported raw-AP differences also favor true KD, so calibration changes alone do not explain the contrast.

The narrow inference is useful: **which object's teacher vector a student receives matters, even after conditioning on its exact label profile and preserving the teacher-vector distribution.** Mere label-profile-conditioned soft supervision with this randomly reassigned confidence did not reproduce the benefit. This makes object-specific information a better-supported investment premise than it was before the control.

The larger **+0.81/+0.60** contrast is against a deliberately corrupted control that itself scores **−0.162443/−0.096321** below hard training. It is not a new gain over the original baseline, not a further improvement to the student, and not a causal decomposition assigning all **+0.65/+0.50** to transferred semantic or geometric knowledge. The perturbation can introduce contradictory confidence or difficulty assignments and alter optimization. Other forms of regularization remain possible; the control only rejects the sufficiency of this particular profile-preserving reassignment under the fixed recipe. Nor does it prove every defect improves individually or that the learner has acquired an interpretable mesh-quality mechanism.

The previous allocation recommendation therefore stands with stronger evidence: test whether the **current teacher** can guide a less constrained student representation before rebuilding the teacher. Keep the teacher, outer dev/cal/held boundary and KD objective fixed. The informative contrast is a bounded trainable-backbone continuation versus a matched head-only continuation from the same KD student initialization, with equal new data exposure and update budget. Comparing adaptation only against an earlier frozen endpoint would also change training duration and would not isolate the benefit of adapting features. Use the original frozen endpoint as an additional reference, not a substitute for that matched control. Teacher targets must remain confined to the relevant outer dev rows, and the teacher remains absent at student inference.

This is an allocation decision, not authorization for a large architecture, epoch, temperature or mixture sweep. The existing reused-fold and meta-in-sample limitations remain; neither this control nor the original KD result establishes leaderboard improvement or a >19 single-model score. The separately completed small DINO duration gain does not create a reason for an automatic duration grid. No extra review or permutation repetitions are requested by this addendum.
