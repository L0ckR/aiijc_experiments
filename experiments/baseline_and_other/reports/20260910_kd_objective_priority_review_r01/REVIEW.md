# Objective and quality-loss inventory

This is a read-only inventory of completed evidence. It does not select a new loss or authorize a fit.

## Direct F1-surrogate inventory

`src/frozen_view_head.py` implements `soft_f1_loss`, `asymmetric_loss`, and `metric_label_weights`. `scripts/colab_context_screen.py` executes `experiment=="asl"` and optional `f1_weight`; completed historical outputs exist at `experiments/baseline_and_other/reports/colab_asl_results.json`. Those Colab context runs are not the current nested Stack7-KD protocol. A completed soft-F1 (soft-Dice-form) auxiliary loss screen exists in `colab_f1_results.json`. No exact current40epoch Stack7-KD comparison was found; no completed Tversky/Lovasz/separate focal-loss run was identified by this bounded search. ASL already includes a form of asymmetric focal modulation, so broad claims that all focal-style ideas are untried would be misleading. This is a bounded inventory finding, not a statement that they were never implemented.

## Completed quality-objective variants

- [paired_siglip_quality_screen_r01](../../../ensembles/reports/20260907_paired_siglip_quality_screen_r01/results.json) trained BCE-only, random-pair, and semantic-pair quality objectives on frozen descriptors. The matched semantic-vs-BCE score differences were reported as +0.046594 and +0.040891, but neither was promoted. These are small-screen quality-only experiments with fixed defect decisions, not the current nested joint Stack7-KD protocol.
- [nested_hardcase_finetune_fold1_r01](../../../siglip/reports/20260907_nested_hardcase_finetune_fold1_r01/results.json) used quality sample weights. Weighted delta was +0.038332 with paired 95% CI [-0.152222, +0.238595]; quality AP fell 0.757592→0.749634. This is weak/mixed one-fold evidence, not a stable benefit.
- [quality_weighted_expert_r01](../../../dino/reports/20260910_quality_weighted_expert_r01/independent_audit/REPORT.md) independently replayed six weighted quality-expert checkpoints. It is a separate quality expert/splice diagnostic, not a replacement for the joint KD loss.

## Strong reference

[20260910_nested_stack7_distill_r01](../../../siglip/reports/20260910_nested_stack7_distill_r01/output/results.json) is the relevant current joint single-head reference. Stack7-KD versus hard BCE was positive in every outer/seed; pooled deltas were +0.648496 (seed42, CI [+0.495477,+0.794811]) and +0.504307 (seed43, CI [+0.357468,+0.655340]). Its loss is fixed 0.5 hard BCE plus 0.5×T² Bernoulli KD at T=2, with fit-only geometry and outer-safe teacher construction.

The later [profile permutation control](../../../siglip/reports/20260910_nested_stack7_kd_profile_control_r01/output/results.json) shows that teacher row correspondence matters, so replacing the loss should not be treated as a cheap generic objective grid. The [good-weight contrast](../../../siglip/reports/20260910_nested_stack7_kd_good_weights_r01/) is current/executed separately and should be read before any further good-weight proposal.

## Priority implication

No completed exact strong-KD F1-surrogate control was found. That absence is not evidence that such a loss would work. `metric_label_weights` is also used in multiple historical frozen-head/single19 paths, including `scripts/single19_quality_curriculum.py`; it implements a quality/defect block weighting distinct from the current KD equal-11-target hard BCE. The inventory did not establish a completed exact-KD matched result for that block weighting. The completed pair-ranking and weighting variants supply only weak-baseline or different-protocol evidence, so another broad loss grid would duplicate known uncertainty rather than resolve it. A future objective test, if chosen, needs one preregistered KD-preserving matched contrast against this exact 40-epoch joint Stack7-KD baseline, with calibration held fixed by protocol and no per-label loss search.

The stated target above 19 remains unachieved; none of these artifacts establishes a single-model path to it.

## Root primary-result verification

Root read the actual `scripts/colab_context_screen.py`, `src/frozen_view_head.py` and the three JSON result arrays. The following are their own paired historical measurements; they are not comparable to current nestedKD scores across protocols.

| Historical screen | Seed42 control→candidate | Seed43 control→candidate | Δ full score42/43 |
|---|---:|---:|---:|
|[Soft-F1 auxiliary0.5](../colab_f1_results.json)|13.782449→13.589040|13.760507→13.623981|-0.193410/-0.136527|
|[quality.5/support-weighted-defects.5 hardBCE](../colab_qualityweight_results.json)|13.782449→13.303641|13.760507→13.472974|-0.478809/-0.287533|
|[ASL](../colab_asl_results.json)|13.782449→13.558456|13.760507→13.712411|-0.223993/-0.048097|

The block-weighted hardBCE screen worsened both quality and defect blocks on both seeds. Its generic weighting formula is the same as the candidate concept, but it lacks currentKD teaching,40epochs and present nested protocol. That makes a strongKD transfer test distinct, not automatically high priority or a validated path to19. Existing soft-F1 is already Dice-form; method naming alone does not create a new experiment.
