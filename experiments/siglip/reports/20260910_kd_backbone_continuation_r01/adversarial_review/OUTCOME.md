# Matched KD backbone continuation: outcome and next allocation

2026-09-10. Independent read-only interpretation of the actual producer results, frozen calibration recipes, prior design and nearest completed head-training controls. No new metric computation, inference, fitting or shared-file edits.

**Decision: the full last-four recipe is not a confirmed improvement, but its representation evidence deserves preservation. If allocating one bounded follow-up, a matched fresh-head test on these fixed adapted descriptors is more informative than another GPU epoch/depth sweep. “The current head is undertrained” remains a hypothesis, not an observed diagnosis.**

## Actual result and reproduction status

[Primary results](../output/results.json), `comparisons`, report the prespecified outer0 development split: dev3976/cal1985/held3003, two seeds, four completed endpoints, 1491 successful updates each and no skips. Total producer time was 3494.250 seconds. The historical KD40 endpoint is a reference; the matched GPU head continuation is the primary control.

| Seed | Head-only | Last four blocks | Full delta | Quality points | Defect points |
|---|---:|---:|---:|---:|---:|
| 42 | 13.899143 | 13.885877 | −0.013266 | −0.093967 | +0.080701 |
| 43 | 13.844084 | 13.971398 | +0.127314 | +0.076437 | +0.050877 |

The full-score signs are mixed. The two positive defect-block deltas are real measured partial evidence, not cross-fold stability or an established leaderboard gain. Both last-four models exceed their historical KD40 reference, but substituting that reference for the matched head control would conceal the seed42 adaptation loss. No seed selection or post-result defect splice is justified by this table.

The producer records exact cached/live initial descriptors, exact discarded train-only head-update parity for both seeds and exact 16-development-row reload probes. Its final evaluation predictions came from loaded checkpoints; it did **not** perform a second complete evaluation replay. At this review's filesystem read, `independent_audit_r02/results.json` was absent, so full independent replay and its uncertainty estimates remain **pending**, not PASS. The initial audit's [FAILURE.md](../independent_audit/FAILURE.md) records a pre-CUDA hash-binding orchestration error. That failure is neither a failed model fit nor evidence of numerical replay mismatch.

## What improved, and where quality points were lost

Raw quality AP improves **0.771992→0.781443** and **0.775394→0.783367**. Its ranking evidence is stronger than a claim that quality representation deteriorated. But reconciled quality AP changes **0.772125→0.770692** for seed42 and **0.774901→0.776337** for seed43. The fixed final procedure does not preserve the entire raw-ranking improvement.

Quality confusion counts explain the thresholded trade-off:

| Seed | TP, head→last4 | FP, head→last4 | FN, head→last4 |
|---|---|---|---|
| 42 | 318→327 | 126→155 | 139→130 |
| 43 | 307→333 | 113→151 | 150→124 |

Both models recover more good objects and also admit more defective ones. For seed42 the extra false positives outweigh the recovery in F1. The [saved recipes](../output/recipes.json) use different cal-selected reconciliation rules/weights: seed42 changes product/alpha0.75 to max/alpha0.60; seed43 changes max/alpha0.95 to max/alpha0.70. This identifies where the ranking-to-decision pathway changed; it does not establish an implementation bug, authorize replacing those rules after reading held outcomes, or demonstrate that recalibration alone would recover a reliable gain.

For raw defect AP, abstract, artifacts, intersection, lowpoly, noisy and simple improve for both seeds; partial and scale worsen for both. Lowpoly F1 improves **0.593509→0.629851** and **0.600000→0.620272**. Partial F1 worsens **0.592000→0.580913** and **0.570136→0.553571**. Thus the observed defect-block improvement is heterogeneous; it is not uniform progress on all ten defects or evidence that all remaining errors are threshold errors.

## The head-refit hypothesis is distinct, but generic extra training is not new

The current last-four loss histories finish at approximately0.84577/0.84580, versus0.84435/0.84424 for head-only. Three aggregate epoch means, different moving features and joint gradient clipping cannot establish head convergence or diagnose insufficient head learning rate. Raw AP and final F1 measure different things; their disagreement is not itself proof of a poorly trained classifier.

Two relevant prior results constrain the proposed explanation:

- [Corrected SigLIP head-update controls](../../20260907_siglip_head_update_regime_cpu_r02/results.json), `records`: one extra B1/acc4 epoch gave **−0.155754/−0.145053** against warm heads; acc64 gave **+0.028812/−0.053188**. The separate [GPU head-only control](../../20260907_siglip_visual_lora_head_control_r01/results.json) fell **13.669082→13.530833**. More head updates are not an untested general remedy.
- [DINO domain gate](../../../../../reports/single19_domain_gate/results.json), `runs`, actually trained fresh identical heads on original versus adapted frozen descriptors: **13.309287→11.650489**, **12.858797→11.575606**. Its [source](../../../../../scripts/single19_domain_gate.py) uses a different masked-domain encoder, 512 adaptation objects, BCE and eight head epochs. Therefore frozen-descriptor head refitting is not globally new, while its exact application to the current KD-adapted SigLIP is not ruled out by that negative experiment.

## One bounded next comparison, if selected

Root accepted this as a conditional viable option after the existing GPU audit, not as an already registered or launched experiment. No third VLM queue is recommended.

Freeze both current adapted backbones. Train a fresh head for each seed using the **original KD40 random initialization, forty-epoch schedule, B64 CPU execution, unchanged width, dev-fitted geometry, teacher targets and sample orders**. Compare against the saved same-seed original KD40 head on unadapted descriptors under that exact protocol. Reuse existing valid controls rather than automatically retraining them; if the old training contract cannot actually be reproduced, expose that discrepancy instead of comparing against an altered baseline. Retain the current joint-continuation endpoints as secondary references.

This tests whether the adapted representation is useful when both representations receive the same downstream learning procedure. It does not isolate a pure head-undertraining cause, because the current adapted features were produced jointly with a trained head. It is a newly motivated, post-result hypothesis on reused development rows, not a preregistered continuation of the already measured test.

The adapted caches do not appear among this producer's saved artifacts: only the initial frozen cache is saved. Extracting both complete adapted descriptor sets requires two additional encoder passes over the necessary dev/cal/held objects; this is **not yet a CPU-only experiment**. Keep that resource cost explicit and use exact checkpoint, transform, ordered-ID and float16-round-trip contracts. No new teacher, backbone training, head-width/learning-rate grid or alternate calibration family is part of the suggested comparison.

Predeclare the same full11 endpoint for both seeds. If the matched full-score improvement remains mixed or negligible, stop this specific rescue path; do not move to another head schedule or favorable block. Even positive results on both seeds remain conditional development evidence requiring assessment of effect size and uncertainty, not an automatic full refit, submission or >19 claim.

Primary producer SHA256: `5773abd07755bb5ae03fb97dd2bfdc0cc38de1fda663646e978cedf5ab511301`.

No additional audit round or user approval is requested; the already running independent replay is sufficient for the pending reproducibility question.


Root completion addendum (2026-09-10T07:19:22.917797+00:00): independent audit r02 passed all four full raw/binary replays; both conditional95%CI include0. Original critique above was written before completion and is preserved. Result SHA-256 `fe11f75d1cebc3d17a93b957bd285a28d424995b2a95700ebfc4970179df16a9`. The mixed-full-score decision is unchanged.
