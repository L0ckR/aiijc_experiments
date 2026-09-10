# Adversarial decision: score-block weighting on the strong KD student

2026-09-10. Bounded read-only review of the actual historical loss runner/results, original KD objective and the proposed fixed contrast. No model execution, new metric calculation, external-model proposal or shared-file edits.

**Recommendation: at most one fixed, inexpensive CPU transfer test is defensible; it should not be presented as new information, a novel loss, or a likely large score jump. Test the exact current KD objective with the existing block-weight reduction before considering any soft-F1/ASL grid. Preserve the already running adapted-feature comparison as the more direct representation test.**

## The strongest objection: this proxy already failed a direct historical test

The completed [qualityweight results](../colab_qualityweight_results.json) and [actual source](../../../../scripts/colab_context_screen.py) implement precisely the proposed general reduction: quality weight0.5 and total defect weight0.5, distributed by positive support on learning rows. With eight-epoch hard BCE, both quality F1 and defect F1 fell for both seeds:

| Historical contrast | Seed42 control→treatment | Seed43 control→treatment |
|---|---|---|
| Support-weighted blocks | 13.782449→13.303641 | 13.760507→13.472974 |
| BCE plus0.5 soft-F1 | 13.782449→13.589040 | 13.760507→13.623981 |
| ASL | 13.782449→13.558456 | 13.760507→13.712411 |

The latter two are actual [soft-F1](../colab_f1_results.json) and [ASL](../colab_asl_results.json) results, not merely implemented options. The historical controls must not be called equivalent to the current KD baseline by comparing their absolute scores: their data, execution and eight-epoch BCE recipe differ. Nevertheless, the negative block-weight test is a meaningful practical prior against “the formula allocates half the points to quality, so weighting its loss by half should help.” The current proposal needs a different explanation: **does the same allocation interact usefully with the already validated KD teacher and forty-epoch learning procedure?** No completed exact strong-KD contrast for that interaction was found in this bounded inventory.

The [quality curriculum source](../../../../scripts/single19_quality_curriculum.py) already uses `metric_label_weights` in **both** arms. Its rejected curriculum result is not another causal test rejecting block weights. Likewise, the later compensated good-example weighting altered rows of the hard quality term, not the allocation among all11 outputs in both KD terms. These historical experiments constrain expectations without providing an automatic veto for a genuinely different controlled interaction.

## The mathematical claim must stay narrow

[The competition scorer](../../../../src/metrics.py) evaluates thresholded quality F1 plus support-weighted defect F1, each multiplied by10. [metric_label_weights](../../../../src/frozen_view_head.py) is explicitly a proxy, not that metric. It uses learning-set support; the actual weighted F1 uses support on the evaluated population. BCE is decomposable over examples, F1 is a ratio of aggregate counts, and quality reconciliation reads defect probabilities. Matching label coefficients does not make the optimization mathematically equivalent to maximizing final score.

Let `h_ij` be the original unreduced positive-weighted hard BCE and `s_ij` the original unreduced Bernoulli KD cross-entropy at `T=2`. The proposed single treatment should be exactly:

`L = 0.5 * mean_i(sum_j(w_j * h_ij)) + 0.5 * T^2 * mean_i(sum_j(w_j * s_ij))`,

where `w_quality=0.5` and `w_defect_j=0.5 * support_dev_j / sum(support_dev)`; the original control has `w_j=1/11`. Retain the original hard positive weights and keep the soft term without positive-class weighting. Fit the label weights once on the corresponding outer development targets, not on cal/held or each minibatch. Preserve the exact original teacher targets and temperature transform.

**Weight sum1 prevents a trivial uniform factor11; it does not preserve gradient magnitude or effective optimization.** The quality coefficient increases5.5-fold against the equal11 mean; rare-defect coefficients become much smaller. Shared-layer gradients, global clipping and Adam moments change. The learning-rate setting remains unchanged, but “same effective step size” would be false. Applying the new weights only to hard BCE would also alter each target's hard-versus-teacher mixture; applying them to both terms preserves that nominal mixture and gives the proposed contrast a clearer interpretation.

## Why this one cheap contrast can still answer a useful question

The current [KD results](../../../siglip/reports/20260910_nested_stack7_distill_r01/output/results.json) provide a much better matched reference: pooled **13.921632/13.865476**, with the original KD-versus-hard gain positive across all three outer folds and both seeds. The [profile-permutation control](../../../siglip/reports/20260910_nested_stack7_kd_profile_control_r01/output/results.json) additionally supports useful object-specific teacher correspondence. Reweighting this fixed teacher supervision is a distinct interaction from the historical hard-only experiment. It could reveal a current allocation problem at low CPU cost; there is no empirical basis to predict the direction.

If selected, use **one candidate per original outer fold and seed: six new fixed CPU fits**, the original initialization/orders/forty-epoch schedule/features/geometry/teacher, and the saved exact original KD controls. Ordinary control replay and source checks suffice; there is no need to add another complete six-baseline training batch automatically. Do not combine block weighting with the current adapted descriptors before the original-feature contrast is measured: that would lose the simplest control and create another interaction selected from reused results.

Primary endpoint: candidate-minus-original KD full11 score pooled over all original outer-held objects, separately for both seeds, with every outer's two score blocks, raw/reconciled AP and quality confusion counts retained. All candidate raw predictions precede calibration; all recipes/binaries precede held scoring. Mixed or non-positive pooled results end this exact weighting transfer, without seed/fold selection, lambda interpolation, threshold rescue or a soft-F1 fallback grid. Two positive point estimates alone do not establish a material gain or authorize an automatic refit/submission. No numerical materiality cutoff has been specified; do not invent one after seeing the outcome. Report uncertainty and the size of the effect plainly.

## Why not prioritize soft-F1 or call this a solution to the representation gap

The implemented soft-F1 is a minibatch ratio; for a label absent from a minibatch, its unsmoothed numerator is zero and its useful negative-example gradient is approximately zero. Its batch expectation is not the global thresholded F1. An added coefficient also changes the relationship to the proven KD terms. Together with the already negative historical soft-F1 result, this makes it a less interpretable next contrast than fixed label reduction. This is an argument about priority and experimental clarity, not a proof that all F1 surrogates fail.

The proposed weighting creates **no new object information**. A gain would show a better allocation within the current fixed representation and teacher, not that missing geometry/visual detail has been recovered. Conversely, a negative result would not establish an information-theoretic ceiling or disprove all objectives. The approximately14.25 teacher score does not explain how to reach19, and neither do small improvements from objective reweighting. Keep this as one bounded CPU question, not the headline strategy for a large jump or a new sequence of broad loss sweeps.

Outer folds have already been used repeatedly for development. New fit isolation and paired intervals do not erase that selection history. No leaderboard improvement or >19 single-model result is established by the sources reviewed here.
