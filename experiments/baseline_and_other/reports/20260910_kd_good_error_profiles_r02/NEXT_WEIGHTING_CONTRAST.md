# Teacher-informed hard-good weighting: bounded feasibility

## Inventory

The current Stack7 KD procedure has **not** tested teacher-informed row weighting. Its completed run uses a fixed hard/soft loss mix but does not change an example's loss weight from the saved outer-dev Stack7 teacher score. The relevant completed artifacts are:

- [`20260910_nested_stack7_distill_r01`](../../siglip/reports/20260910_nested_stack7_distill_r01/REPORT.md): six outer-dev KD students, each using the saved in-sample outer-dev Stack7 meta-teacher targets. Its model loss changes soft targets, not sample weights.
- [`20260910_quality_weighted_expert_r01`](../../dino/reports/20260910_quality_weighted_expert_r01/REPORT.md): a distinct one-output DINO+SigLIP quality expert tested uniform, all-good ×2, and visual-neighbor rare-good weights. All-good ×2 was negative on both seeds; rare-good was mixed/negative. This is not a joint KD student and its rarity signal was visual kNN, not the current teacher.
- [`20260910_quality_outer_split_expert_r01`](../../dino/reports/20260910_quality_outer_split_expert_r01/REPORT.md): a larger direct quality-expert replacement was negative. It is a single-output splice diagnostic, not a sample-weighted joint KD run.
- [`20260907_nested_quality_hardcases_r01`](../../siglip/reports/20260907_nested_quality_hardcases_r01/experiment.json) and its `nested_hardcase_finetune_fold1_r01` continuation: an inner-OOF hardcase-weighted fine-tune was actually measured. Its score delta was +0.038332 with CI [−0.152222, +0.238595], while quality AP fell 0.757592→0.749634. It is weak/mixed historical evidence, not an untested recipe, and it is not the current three-outer Stack7 teacher procedure.

Thus, repeating all-good ×2, kNN rare-good, an isolated quality expert, or the old hardcase preparation would be duplicate or weakly motivated.

## One predeclared contrast, if a new weighting run is approved

Use the completed `20260910_nested_stack7_distill_r01` six true-KD checkpoints/predictions as the matched control. Train **only six new candidate fits** (outer 0/1/2 × seed 42/43), preserving its exact student, initialization state, 40 orders, geometry scaler, SigLIP cache, optimizer, 40 epochs, hard/soft KD mix, calibration staging, and held evaluation.

For each outer development row, take its saved `teacher_target_t2[:, quality]` from `teacher_inputs_before_labels.npz`. Define a fixed hard-good group as:

```text
true quality = 1 AND saved T=2 teacher quality target < 0.5
```

Apply an extra weight to **only the quality hard-BCE element**:

```text
hard-good quality element: 2.0
other true-good quality elements: (n_good - 2*n_hard_good)/(n_good - n_hard_good)
quality-negative elements: 1.0
all ten defect hard-BCE elements: 1.0
all eleven soft-KD elements: unchanged
```

This preserves the **positive quality hard-BCE coefficient sum** within each outer development split; it does not preserve the realized loss or gradient magnitude. It leaves all defect and soft-teacher learning intact, and does not splice or override any final output. It is a joint eleven-output student. The fixed `.5` boundary is the teacher's decision boundary; no confidence cutoff, multiplier, or seed may be selected after metrics.

The current saved outer-dev teacher tensors make this feasible: hard-good counts are 209/610, 204/609, and 202/610 for outer 0/1/2 (34.3%, 33.5%, 33.1% of true-good development rows). These counts are a source-data feasibility check, not a validated link to held persistent false negatives.

Primary comparisons must be candidate minus the saved true-KD control, pooled over the original 8,964 outer-held IDs separately for each seed, with the existing fixed per-outer calibration protocol. Report quality TP/FP/FN, full score, per-outer blocks, raw/reconciled AP separately, and a predeclared outer-stratified paired interval. Do not compare against a chosen hard label, choose a fold, refit a teacher, or create a final-output quality splice.

## Why it is only a candidate

The completed error analysis shows KD-rescued and persistent-FN true-good rows have lower outer-dev visual good-neighbor support than retained true-good rows, but nearest cosine is similar. That is descriptive, not evidence that a training weight fixes the errors. Moreover, KD increased false-good counts by 21 and 30 across the two seeds. The teacher is meta-fit in-sample on each development split, so its hard-good score is not an independently cross-fitted difficulty signal. These are adequate reasons for one strictly matched contrast, not a claim that weighting is likely to improve the student.
