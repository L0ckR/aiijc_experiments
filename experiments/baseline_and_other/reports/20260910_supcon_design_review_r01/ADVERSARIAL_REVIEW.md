# Adversarial review: one fixed SupCon experiment

2026-09-10. Design and historical-results review; train1553 profile diagnostics only. No fitting, screen/extended metric calculation, model changes or GPU actions. The executable implementation was not available for final source review at this point.

**Decision: the four-fit CPU experiment is worth one bounded attempt in parallel with native PointNeXt extraction, but it is a lower-priority regularization test.** It supplies no new geometric evidence, and the training data do not support presenting it as a rare-defect expert. Do not let its implementation or tuning delay the stronger pending PointNeXt transfer decision or completed large-DINO analysis. No additional alternative candidate is warranted merely to replace this defensible small test.

## 1. It is not the previously tested ranking loss, but prior results constrain expectations

`scripts/paired_siglip_quality_screen.py:pair_loss` optimizes `softplus(bad_quality_logit − good_quality_logit)`. That experiment adapted a frozen-SigLIP head for eight epochs, kept ten defect outputs fixed, and used sole-simple/sole-lowpoly negatives with good anchors. Its completed `experiments/ensembles/reports/20260907_paired_siglip_quality_screen_r01/results.json` gives semantic-pair minus BCE score **+0.046594 / +0.040891**, while quality AP falls **−0.000665 / −0.003125**. Relative to the original warm candidate the scores fall **−0.150685 / −0.020042**. The small paired effect was preserved; this recipe failed promotion.

The proposed loss instead constrains a normalized shared representation and learns all eleven outputs. No completed SupCon-style embedding objective was found in the bounded inventory. It is therefore a new hypothesis, not a justified claim that “contrastive learning already worked.” It is also an adaptation of SupCon to cached descriptors, joint BCE and dropout, not reproduction of the original image-training protocol. [SupCon paper](https://arxiv.org/abs/2004.11362)

## 2. Exact-profile positives mostly help common profiles; rare classes get a different task

I inspected only the fixed 1553 training labels and the existing 40-epoch B64 orders from `20260910_pointnext_local_head_r01`. There are **80 exact ten-defect profiles**, of which **40 have one object**. The largest profiles are noisy-only356, simple-only255, good234, abstract-only145 and lowpoly-only134. Mean other-object positive count per anchor is **7.84475 / 7.84717** for seeds42/43, but **12.2505% / 12.2939%** of anchor presentations have no other object with their exact profile.

| Anchors carrying this defect | No other-object profile positive, seed42 | Seed43 |
|---|---:|---:|
| scale | 97.22% | 96.94% |
| intersection | 85.97% | 86.53% |
| artifacts | 57.87% | 57.03% |
| open | 53.39% | 53.92% |

The second dropout realization prevents an empty positive set, but for these anchors the objective is largely instance consistency plus separation from other profiles. It does not provide missing examples of a common rare-defect representation. Among distinct-profile training object pairs, **7.8904% share at least one positive defect**; the exact-profile rule nevertheless treats them as contrasts. Repulsion may oppose useful factor sharing between single- and multiple-defect objects. This is a plausible failure mechanism, not measured harm. Keep the proposed mask fixed; do not silently add overlap weighting, oversampling or a changed mask after seeing these diagnostics.

The diagnostics used manifest SHA `6fe57dda079c6d9ac2402a8c9c924f4a1865c394a11fa3787a884bd7d4b8bc4f` and order NPZ SHAs `49c225086f0651c45ad6640b3796bfdead1356e11b154896d769ee6ff53cdd63` / `79943b2af61e5ac7afc8f11018c5cfc3e9b5eeb94f880d9a97a7860120259bbf`. Computation: encode each train row as its ten-bit profile; for each fixed batch count equal-profile objects excluding self; average the zero-count indicator over the same object's 40 presentations. No held labels informed these measurements.

## 3. The matched control is mandatory; a historical one-forward model is insufficient

Use exactly four fits: seeds42/43 × lambda0/.1, with fixed final epoch40. Both arms must share initialization, order, optimizer/scheduler, two stochastic forwards, and projection512→128 computation. Classification loss is **the average of the two BCE losses**, not BCE of averaged logits. Projection initialization must not change the base initialization between arms. There must be no reseeding between the two dropout views, no extra treatment-only dropout, and no additional treatment-only classifier update.

Read the differentiable512-D prefix after the existing stochastic path and before the shared final linear classifier. Compute normalized projected embeddings for both views; do not detach the prefix or substitute the fixed cache embedding. At inference use the same deterministic eleven-output base path in both arms; the projection does not become a new output model. Check zero-coefficient base/logit/gradient parity against the matched two-forward computation, and nonzero treatment gradient reaching the shared prefix. Similarity-mask tests must match the actual embedding concatenation order, exclude self only and keep each object's second realization positive. Stable denominator masking must not introduce `0 × −inf` NaNs.

The author-associated implementation supports all-view anchors, custom positive masks and temperature/base-temperature defaults0.07. It does not establish that coefficient0.1 or exact multilabel-profile classes are optimal here. Keep tau=base_tau=.07 and lambda=.1 as fixed hypotheses; record BCE and SupCon losses separately because a coefficient of0.1 does not ensure a small gradient contribution. [Reference loss implementation](https://github.com/HobbitLong/SupContrast/blob/master/losses.py)

## 4. Evaluation must answer the joint-model question without another selection loop

Reuse train1553/cal500/screen1021, image L2/concatenation and the saved train-only766-geometry preprocessing. All four final models and raw cal+screen outputs, with reload checks and hashes, must be frozen before opening calibration labels; all four saved calibration recipes and binaries must precede screen labels. Report paired score, quality and weighted-defect contributions, all-label raw/reconciled AP and F1. The comparator is the newly trained two-forward BCE control. PointNeXt's historical zero arm has a different forward budget and is descriptive context only.

The screen already has development history. A tiny threshold-driven F1 increase with deteriorating raw ranking would repeat the warning seen in the old pair-ranking experiment; it cannot justify an immediate expensive extension. Raw quality AP alone is also not a veto on an otherwise meaningful joint-model defect improvement. Assess the complete score decomposition and paired uncertainty. Do not select a seed, a defect subset, a different epoch, temperature or coefficient on screen outcomes.

## 5. Priority and stop criteria

The PointNeXt screen already provides source-positive deltas local−zero **+0.548708 / +0.304886**, with local−mean still mixed. Resolving that transfer question is more valuable than assuming another head objective will create missing information. The new SupCon trial is justified by spare CPU time while extraction runs, not by superior evidence or an expected large jump.

A few CPU minutes is an estimate, not an observed duration. Keep the fixed four-fit scope and declared execution budget; save partial/failure evidence if it cannot finish, rather than reducing epochs and reporting a different experiment. If treatment loses or produces only mixed/tiny effects, stop this exact recipe without a follow-on sweep. If it gives a clear paired improvement, retain it as a candidate with the full controls; no automatic refit, PointNeXt fusion, submission or >19 claim follows. A negative result would reject this frozen-head/exact-profile/dropout recipe, not all supervised contrastive learning.
