# Independent adversarial LB postmortem: KD43 quality candidate

2026-09-10. New user-reported LB: **14.537282010798101** for candidate SHA `0a9625a3ab5294f56684c635abf16021069956f5283a6122a8837b8ada76223f`. Previous best was reported as **14.59367** for SHA `b158856d899c637cff7728d6ef8c53b9941af14b670ada1d134fb4ab3a33dab3`. The change is approximately **−0.056388 score points**; its precision is limited by the five-decimal previous report.

**Conclusion: this candidate failed predictively on the reported leaderboard. Restore the old CSV as the best observed reference.** The experiment and its small positive local finding remain valid historical observations. This document does not modify the earlier decision to try an explicitly exploratory candidate, and does not retrospectively pretend the negative LB was known then.

No training, new recipe, threshold optimization, model inference or test-label inspection was performed in this postmortem. Sources reviewed: actual refit code/config/results, quality recipes, nested evaluation source/results, the parent meta-crossfit construction, and the subsequently completed frozen-recipe replay. I independently checked the decisive binary equality from the saved test arrays.

## What is established

The new CSV changes exactly six quality cells0→1, predictedgood136→142; all6690 defect cells and ID order are exact copies of the previous CSV. The completed [independent audit](independent_audit/results.json) passes checkpoint identity, initial state,40 data orders, preprocessing of669 rows, exact checkpoint forward, calibration/mixing, final binaries and CSV. Thus the result is not currently explained by a demonstrated export, alignment, checkpoint-loading or arithmetic error.

Given the unchanged defect predictions and the same evaluated rows/metric, the negative leaderboard delta belongs to the quality term. It is not a loss of the previously preserved defect block. The six changes were never verified repairs: their aggregate effect on the evaluated quality F1 was adverse.

A useful conditional bound follows without inferring individual labels. **If all six changed rows are included in the leaderboard evaluation**, let `G` be the truegood count, `T` the old TP count, and `t` the truegood count among the six added positives. Old/new quality F1 are `2T/(G+136)` and `2(T+t)/(G+142)` when the whole669-row CSV is scored. A decline requires `t < 6T/(G+136) <= 3`; therefore **at most two of the six additions are truegood, and at least four are falsegood**. The same argument applies to an evaluated subset only if all six changes are included, with its appropriate old positive count. If public LB uses an unknown subset omitting changed rows, the bound on all six cannot be asserted. It does not identify any particular sample's target and is not a basis for hand-editing the next CSV.

## Why the local result was weaker than its headline

The original prespecified equal-mean42/43 candidate was negative: **−0.033254 pooled**, with outer1−0.203416. Seed42 was−0.047930. Seed43 was then selected posthoc because it gave **+0.051144**, with three positive outer point estimates. That selection was explicitly disclosed, but it still makes the selected local estimate optimistic. A seed is not an intrinsic property that guarantees the same advantage after full-data retraining.

The seed43 improvement was dominated by outer0, which had already informed the quality-only hypothesis: outer deltas **+0.153709/+0.021928/+0.001572**. Combined outer1+2 was only+0.013173. Its conditional95%CI **[−0.018641,+0.118771]** included0 and did not account for the posthoc seed choice, earlier repeated development use, or final refit variation. This supports an exploratory attempt, not a reliable predicted gain; the LB has now supplied negative evidence about that attempt.

Local confusion counts were TP1038→1037 and FP467→445: the net local improvement mainly removed falsegood. The test candidate instead only added six good predictions. These different directions were known before submission and recorded in the prior outcome. The local FP reduction was therefore not a demonstrated mechanism of the deployed test changes. Its failure to transfer is now observed, but those counts alone do not identify why.

## Local validation and production were not the same probability/calibration pipeline

| Element | Nested local evidence | Actual full-refit/export |
|---|---|---|
| Student supervised fit | Own outer-dev3976/4025/3974 | All8964 |
| Teacher | Own outer-meta, in-sample on dev, over inner-OOF base7 | Final full-meta, in-sample on8964, over base7 OOF |
| Stack7 probabilities mixed with student | Own outer dev-refit Stack7 on its cal/held | Final full-refit Stack7 on test |
| Quality calibration input | Own-outer cal1985/1974/1994, common to Stack7 and student | Old production Stack7 meta-crossfit raw plus pooled KD own-held OOF |
| Calibration application | Same outer's disjoint held |669 test rows from full-data models |
| Geometry fitting | Own student dev only | All8964 training rows |

The deployment calibration reuses a different Stack7 estimator from the original nested evaluation: `scripts/build_refit_seven_meta.py` cross-fits the meta layer by original folds over the assembled base-OOF table. The nested evaluator instead uses each outer meta trained on that outer's dev inner-OOF and evaluates its dev-refit producers. Both produce held-looking arrays, but they are **not the same fitted models or construction**. Calling them both OOF does not prove equal confidence distributions or fully equivalent nesting.

The old production recipe is reproduced exactly by its saved meta-crossfit inputs. That is a strong implementation/provenance control, but it does not validate transport of the new mixed-quality calibration to the fully refitted KD student. The meta-crossfit recipe also inherits the parent's construction: it must not be upgraded into a claim of a newly fully nested unbiased validation procedure.

The actual quality recipes are materially different. The outer-specific selected seed43 recipes were:

| Recipe | Reconciliation | Alpha | Threshold |
|---|---|---:|---:|
| Nested outer0 |product|0.35|0.4657582323|
| Nested outer1 |product|0.65|0.3456190334|
| Nested outer2 |product|0.60|0.3799418896|
| Old production Stack7 |product|0.60|0.3708312423|
| New production Stack7+KD43 |product|0.70|0.3286319940|

Here alpha is the weight of raw quality relative to the product of ten no-defect probabilities. It is distinct from the fixed0.2 KD mixture weight. The complete11-column quality-side mixture changes both the raw-quality score and the ten inputs to the product; retaining final defect bits does not freeze those internal quality-context probabilities.

The lower deployment threshold alone does **not** prove a calibration bug: its score scale, raw quality, product inputs and alpha changed together. Likewise, the different local/test decision direction does not prove domain shift or a bad full-refit teacher. The final teacher is legitimately used only for training, not for final-student calibration; meta in-sample training targets match the parent role. No observed code error has been established from those design differences.

## What failed versus what remains a hypothesis

**Measured failure:** a posthoc small local quality gain did not improve this submitted candidate's LB; the changed evaluated quality answers reduced aggregate quality F1. The mean-primary failure and weak outer1/2 confirmation should limit confidence in the selected seed.

**Plausible, not isolated causes:** seed selection noise; producer/student changes during full8964 refit; nested-to-production meta-score differences; finite-sample quality calibration and reconciliation; and dataset differences. All can coexist. The current evidence does not assign a fraction of the LB loss to any one of them, and numerical replay does not establish predictive transport.

In particular, neither “the student is bad” nor “the threshold caused the loss” follows as a causal conclusion. The defect-preservation intervention worked as implemented; the selected quality intervention did not pay off on LB.

## Completed frozen-recipe decomposition

The root's [saved-array replay](lb_postmortem/results.json), implemented in [analyze.py](lb_postmortem/analyze.py), now measures the proposed four corners. All recipes and raw probabilities were already saved; none was fitted for this analysis.

| Test quality-side probabilities | Saved quality recipe | Predicted good | Low→good vs old CSV | Good→low vs old CSV |
|---|---|---:|---:|---:|
| Original Stack7 | Old |136|0|0|
| Original Stack7 | New |142|6|0|
| Fixed0.8/0.2 Stack7+KD43 | Old |129|1|8|
| Fixed0.8/0.2 Stack7+KD43 | New |142|6|0|

**Original Stack7 probabilities with the new recipe reproduce the actual candidate's quality bits on all669 rows exactly.** I independently evaluated the frozen new recipe on both saved probability arrays and verified `np.array_equal` against each other and `final_binary[:,-1]`. This is stronger than equal positive counts. Since the defect bits were also retained, the delivered candidate is binary-equivalent to recalibrating the old model with the new recipe on this test set. The six changed-row scores and margins are preserved in [six_changed_objects.csv](lb_postmortem/six_changed_objects.csv).

Thus the changed test probabilities are not necessary to reproduce any delivered binary change, conditional on the already learned new recipe. This does **not** prove KD is useless: its OOF probabilities contributed to fitting that new recipe, and with the old recipe its test probabilities do change nine decisions. It also does not reveal the LB of those nine counterfactual decisions or justify another submission. The measured equivalence isolates a computational dependence, not the generalizable causal source of the leaderboard loss.

On deployment calibration arrays the old pipeline predicts1536 good and the new pipeline1636; nested held counts instead move1505→1482. The two calibration corners using the new recipe predict1619 with old probabilities and1636 with mixed probabilities. This confirms that the recipe is consequential beyond the six test rows. These are different calibration/evaluation constructions; the counts establish a transport warning, not a like-for-like F1 improvement or proof of label leakage.

## One useful remaining audit before another LB candidate

**Complete the same-ID comparison of nested Stack7 OOF and production meta-crossfit calibration scores, holding the saved KD43 OOF fixed.** Apply only the already saved recipes and tabulate raw-quality/product scores, threshold margins and decision changes by original outer fold. Separate the effect of changing the Stack7 calibration array from the effect of changing its frozen recipe, and explain the1536→1636 deployment-calibration expansion versus the1505→1482 nested-held contraction. Any label-based diagnostic must be described according to its actual calibration role, not promoted to a fresh unbiased validation score.

This closes the specific unmeasured calibration transition. It requires **seconds to a few minutes of CPU array analysis**, no model execution, refitting, threshold search or new CSV. Do not turn the completed four-corner table or the six affected IDs into a new leaderboard selection loop.

Historical sources remain unchanged: [prior exploratory delivery decision](ADVERSARIAL_OUTCOME.md), [refit results](output/results.json), [new quality recipe](output/quality_recipe.json), [nested result](../20260910_stack7_kd_quality_nested_r01/output/results.json), [nested recipes](../20260910_stack7_kd_quality_nested_r01/output/recipes.json), [old production meta calibration](../20260909_stack7_full_refit_r01/meta_fit/results.json).
