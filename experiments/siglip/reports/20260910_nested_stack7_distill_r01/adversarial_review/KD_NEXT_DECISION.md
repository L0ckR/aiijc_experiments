# Stack7 distillation: independent interpretation and next decision

2026-09-10. Read-only review of AGENTS/experiment skill, previous priority reviews, the executed runner/config, primary results, report, teacher-lineage check and completed independent audit. No training, inference, new threshold fitting, new held predictions or shared-file edits. Numbers below are from existing result fields; differences between stored metrics are descriptive arithmetic.

**Decision: retain this as a substantive positive single-student branch. Before paying for a new teacher or a large GPU extension, run one bounded six-fit CPU control that preserves the KD loss and label-conditional teacher distribution but removes the teacher vector's correspondence to its particular training object. This tests the most consequential unresolved explanation of the gain. It is a new scientific contrast, not another approval or replay round.**

Primary results: `output/results.json`, SHA `70f9598d3fb957ff7e2a4b4b64a096c898354d238e8b27dd15a090f1ff73739d`. Independent audit now reports PASS: `independent_audit/results.json`, SHA `8d037b2765237bf0227d7c2b24ebed525964b4993085edf46018c87b201b6c79`, with all 12 raw and binary replays exact and three teacher tensors reconstructed. This review read its results/report; it did not rerun or independently re-audit that verifier.

## 1. Preserve the gain; it is broader than threshold movement

`pooled_outer_held` records KD scores **13.921632 / 13.865476**, versus hard **13.273136 / 13.361169**. All six `comparisons` for individual outer×seed pairs are positive in both quality and weighted-defect blocks. Pooled raw AP improves for **all 11 targets in both seeds**, and raw quality AP improves within each of the six outer×seed pairs. Consequently, the gain cannot be explained solely by choosing different thresholds or cross-fold probability scales.

The quality contribution is **+0.404398 / +0.285382 points**, and the defect contribution **+0.244098 / +0.218925**. Quality TP rises from 963 to 1065 and 946 to 1024, while FP rises from 570 to 591 and 495 to 525. The student recovers more good objects, with some additional false positives; do not call it an unqualified precision improvement. Individual defect F1 is not uniformly positive: intersection declines in seed42 and partial slightly declines in seed43, despite their improved AP.

The independent conditional score intervals exclude zero: approximately **[+0.498774,+0.795922] / [+0.357321,+0.655340]**. They condition on these already trained models and this repeatedly used development population. They do not include project-wide selection, retraining variability, overlapping outer training sets or unknown leaderboard shift.

## 2. Main unresolved explanation: object-specific teacher information versus loss regularization

The matched hard model is a valid control for the **whole recipe change**. Initialization, sample orders, optimizer, architecture and 40-epoch schedule are paired (`scripts/train_nested_stack7_distill_r01.py:324–353`). But `loss_for_arm` changes more than the source of labels: hard training uses weighted BCE alone; KD halves that term and adds unweighted temperature-2 soft BCE multiplied by `0.5*T²` (`:110–136`). This changes class weighting, confidence targets and gradient magnitudes as well as supplying teacher predictions.

Thus the results establish that this KD recipe helps this frozen student, but do not yet show how much of +0.65/+0.50 depends on the ensemble's **object-specific** distinctions. Better ranking is consistent with useful teacher knowledge, but regularization can also improve ranking. This distinction matters when deciding whether to invest in a more expensive teacher, additional teacher coverage or backbone adaptation. It is not a reason to retract the existing positive result.

## 3. Outer isolation is supported; teacher targets are not fully cross-fitted

The source reconstructs each teacher from its 21 inner producer files, verifies producer jobs/reports and matching meta fit IDs, and excludes the teacher's own outer cal/held partitions (`:163–238`). Root's `experiments/baseline_and_other/reports/20260910_next_single_model_priority_r01/TEACHER_LINEAGE_CHECK.json` records those checks for 63 producers and three meta models. The student uses only that outer's dev rows for hard/soft losses and preprocessing. No new leakage defect was found in this bounded review.

The saved meta was fitted on those same dev labels; its predictions are meta in-sample. That is legitimate training supervision under the outer boundary, not proof of label-independent per-row targets. Reuse of a row in other outer training partitions is normal nested evaluation, not leakage into its own model. Similarly, the runner's “before held labels” staging is per model/outer; all label columns are physically parsed by `read_labels`, and another outer can use these rows for training. The defensible claim is exclusion from the relevant fitted model and calibration—not that the process has never encountered any of these values.

Do not expand teacher training onto the existing cal/held rows to obtain more coverage while retaining the same validation claim. That would change the estimand and require a new partition protocol.

## 4. The absolute endpoint is promising, not yet a strongest-model win

The existing same-outer Stack7 reference is **14.252818** (`experiments/ensembles/reports/20260908_nested_seven_producers_r02/evaluation/results.json`, `pooled.stack7.metrics.score`). The student remains approximately **0.3312 / 0.3873 points below it**. That reference is not an inference component of the student and is not a theoretical ceiling. Historical fine-tuned SigLIP scores around 14.29 use a different training/calibration protocol; neither directly rank them above this pooled endpoint nor claim this endpoint surpasses them.

A single FrozenViewHeadV2 evaluated through three outer models estimates a single-model training procedure; the pooled value is not the score of one already-refitted full-data checkpoint. No submission or >19 result follows from this experiment. The prior teacher weakness and frozen feature limitation are both possible remaining constraints, not diagnosed causes of the entire five-point gap.

## 5. One next bounded experiment

Add **one control arm only**, six CPU fits: the same three outer folds × seeds42/43, using the exact current KD loss, student, saved initializations, sample orders, geometry transform, optimizer and 40-epoch horizon. Reuse the six true-KD and six hard endpoints as fixed references; do not retrain or select among them.

Within each outer **dev** partition, group objects by their full binary 11-label profile. With one fixed, recorded mapping seed, permute the complete teacher temperature-2 vector among distinct objects within each group. Implement a derangement for groups of size at least two; keep singleton groups unchanged and record the fraction of rows actually permuted, including the good profile. Use the same frozen mapping for both student seeds. Preserve the entire vector, rather than independently shuffling columns: this retains within-profile joint teacher-confidence structure and all marginal targets, while breaking their alignment with individual objects. These grouping labels are legitimate training inputs; freeze the mapping and configuration before any new calibration/held outcome.

This controls label-conditional smoothing, teacher confidence distribution, soft-term weighting and temperature without choosing arbitrary smoothing strengths. It tests the value of object-specific target alignment **within observed label profiles**; singleton coverage and residual information retained by the grouping limit the conclusion. It does not test the removal of every possible kind of teacher knowledge.

Primary comparison: true KD minus profile-permuted KD on all 8964 pooled held rows for each seed, with the same independent calibration procedure and every outer/block result reported. No permutation, epoch, temperature or mixture grid. If true KD improves both pooled endpoints with concordant ranking evidence, prioritize adapting this SigLIP student with the existing teacher before engineering a new teacher pipeline. If the control reproduces most of the gain or the contrast is inconclusive, preserve the useful soft-loss branch but stop claiming the ensemble's object-specific information is the established cause; do not launch a teacher-expansion campaign on that premise.

The existing 12 fits took 456 seconds, so six similar fits should cost roughly four minutes, subject to actual concurrent CPU load. This is the recommended immediate allocation over a new backbone fine-tuning campaign, not a mandatory prerequisite for every future GPU experiment. The current DINO duration run need not be interrupted. Stop this control after its fixed six endpoints; no automatic follow-up sweep or production promotion is implied.

**Resolution recorded before finishing this review:** root accepted this objection and requested preparation of the six profile-permuted control fits, fixing the permutation seed to `20260910 + outer`, with derangement for groups larger than one and unchanged singleton groups. Preparation is authorized; this review does not assert that those fits have started or completed. The original positive KD result and its completed independent audit remain intact. No additional review round is requested here.
