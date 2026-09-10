# Compensated hard-good weighting: independent critique

2026-09-10. Read-only review of `NEXT_WEIGHTING_CONTRAST.md`, the completed descriptive analysis, original KD/profile-control results and the nearest earlier weighting results. No fitting, source changes, threshold selection or new held predictions.

**Decision: one fixed six-fit CPU contrast is justified while the main matched GPU adaptation proceeds. It is a modest, falsifiable way to correct teacher-disagreed good labels within the newly successful KD recipe—not a demonstrated solution to missing data, a repetition of all-good×2, or evidence that another weighting sweep is warranted.** No additional user approval or preliminary model campaign is needed.

## 1. The compensation is valid, with a precise and limited invariant

Let `G` be the number of true-good dev rows and `H` the subset whose saved teacher quality target is below0.5. The proposed easy-good multiplier is `c=(G-2H)/(G-H)`. Then `2H+c(G-H)=G`, as intended.

| Outer | G | H | Other-good multiplier |
|---|---:|---:|---:|
| 0 | 610 | 209 | 0.478803 |
| 1 | 609 | 204 | 0.496296 |
| 2 | 610 | 202 | 0.504902 |

There is no negative-weight flaw for these recorded inputs. Require finite weights, `G>0`, `H<G/2`, correct row counts and the preserved sum before fitting. If another input violates that condition, fail explicitly rather than silently clip the compensating coefficient or change the multiplier.

The invariant is **total positive-quality hard-loss coefficient over the whole dev split**. It does not preserve actual loss, gradient magnitude, effective sample size, per-batch positive weight or clipping frequency. Roughly one third of good examples now receives about two thirds of that coefficient mass. Their losses may already be larger, making this a substantial intervention despite the preserved sum.

Implement it on unreduced hard BCE elements, retaining the existing positive-class weights and original mean over all batch×11 elements. Multiply only the quality hard-BCE element by the row coefficient. Do not average quality separately, normalize by the current batch's weight sum, reweight a whole 11-output row, or multiply the soft-KD term. Those alternatives change the stated experiment. The original `.5 weighted-hard + .5*T² unweighted-soft`, `T=2` contract remains otherwise fixed.

## 2. The teacher disagreement signal is permitted, not independently validated hardness

The raw teacher quality target below0.5 identifies a zero-logit disagreement with a positive hard label; temperature scaling preserves that boundary. It is **not necessarily the teacher's final calibrated/reconciled quality decision boundary**, which also uses a calibration recipe and defect predictions.

The teacher meta is in-sample on the relevant outer dev. That does not leak cal/held targets into this proposed training loss, provided every weight and target comes only from that outer dev package. But teacher disagreement can mark ambiguous annotations, atypical good objects, missing representation or model error. Neither the disagreement itself nor lower held good-neighbor fractions establishes which cause applies. The proposal must remain a test of redistribution based on this signal, not a claim that those rows are proven underrepresented clean examples.

Freeze per-row IDs, teacher-source hashes, hard/easy membership, weights and split summaries before the first new fit. Keep the saved initialization, orders, scaler, cache, teacher, loss mixture and calibration protocol from original KD. The saved **true-KD** predictions are the control, not hard-only or profile-permuted outputs chosen because they score lower.

## 3. Earlier teacher-informed weighting was actually trained

The inventory correctly distinguishes the negative all-good/density quality experts from this joint KD intervention. It is incomplete if it leaves the impression that the earlier nested hardcase work stopped at preparing weights. A downstream training comparison exists at `experiments/siglip/reports/20260907_nested_hardcase_finetune_fold1_r01/results.json`:

- `comparisons.weighted.delta_score`: **+0.038332**, paired95% interval **[−0.152222,+0.238595]**.
- Quality AP: **0.757592 → 0.749634**.

This is weak/mixed precedent for the broader hardcase-weighting idea, not a reason to promise improvement or to declare all weighting exhausted. The specific novelty now is **compensated positive-quality element redistribution inside the already validated joint Stack7-KD student**, evaluated on all three outer partitions and both seeds. Do not call teacher-informed weighting itself untried.

## 4. Predictive tradeoffs remain coupled

The original KD branch already added21/30 false-good predictions, although its net quality and full-score gain was clear. Increasing emphasis on teacher-disagreed good rows could recover additional true positives, but could also enlarge decision regions into nearby bad objects or lose easy-good anchors after halving their hard weights. The direction is empirical; fixed total coefficient mass does not prevent extra false positives.

Likewise, “defects and soft KD unchanged” is accurate only for their target arrays and explicit loss coefficients. Shared student parameters, clipping and quality reconciliation couple the outputs, so defect probabilities/F1 and final quality can all move. Report full score, quality TP/FP/FN, both metric blocks and raw/reconciled AP for every outer and seed. A recall increase alone is not success. Do not repair a negative full11 result by selecting a seed, substituting a quality column or retuning thresholds on held rows.

## 5. Resource allocation and stopping

Six comparable frozen-head fits should cost minutes, making one fixed contrast reasonable alongside the longer GPU experiment. It should not delay that backbone test, refit teachers or expand into confidence-cutoff/multiplier/normalization alternatives. Retain the positive original KD branch whatever this candidate does.

Judge the predeclared pooled full11 contrast against true KD for both seeds and show all outer/block results and conditional uncertainty. Negative or mixed evidence ends this particular weighting escalation; it neither disproves every weighting method nor justifies another adaptive grid. A positive result still requires the usual matched interpretation and retains the reused-development and teacher-meta-in-sample limits. No result for this proposed candidate is asserted by this review.
