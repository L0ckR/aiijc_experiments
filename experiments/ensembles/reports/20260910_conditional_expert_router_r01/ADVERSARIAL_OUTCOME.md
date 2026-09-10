# Independent adversarial outcome: conditional expert router

2026-09-10. Reviewed the completed producer artifacts; no training, rescue, recalibration, or code modification was performed. This is an interpretation review, **not the pending independent numerical/lineage audit PASS**. Source SHA is `cf380a6bab2b61df4493d688b5cccc1eef5367860b3d26d3a1da45285e86e1ec`; config SHA is `9dde2fe52766318d6439e001f8286060f48bb3de8b10b9edb9f2484ad3463db4`.

**Decision: reject promotion of this hard-selection recipe. Retain the trained routers and the positive context comparison.** The requested learning experiment was actually completed:18 fits,40 epochs each,27.35 s reported. A learned object-dependent selector exists; it does not improve the best ensemble. No new submission, seed selection, soft/hard switching, or rescue grid follows.

## Main result and matched comparisons

All ten final defect columns are fixed Stack7 outputs by protocol. The producer reports the same weighted-defect F1 `0.7036968257` throughout, so every full-score difference is a quality difference times10.

| Method | Seed42 score | Seed43 score |
|---|---:|---:|
| Stack7 |14.252818|14.252818|
| Global hard / analytic fixed expert |13.135128|13.135128|
| Global soft |14.150819|14.159558|
| Score-only hard |13.652990|13.645905|
| Context hard — primary |13.825059|13.798679|
| Context soft — secondary |13.862744|13.838724|

Primary context-hard deltas are **−0.427759/−0.454139**, conditional95%CI **[−0.587194,−0.278987]/[−0.599995,−0.301405]**. Context hard loses to Stack7 in all six outer/seed cells. Context soft also loses with wholly negative reported intervals. No declared variant exceeds Stack7.

Score-only hard exceeds global hard by **+0.517863/+0.510777**, with positive reported CIs. Context hard further improves score-only hard by **+0.172069/+0.152774**; its CI is **[+0.004717,+0.338347]/[−0.003220,+0.315818]**. Context improves five of six individual outer/seed comparisons against score-only; outer1/seed43 is negative. Thus context has a useful conditional point estimate within the hard-selector family, but its repeatability is limited and it does not establish a better ensemble.

Global soft is much stronger than global hard and also stronger than either sample-dependent hard arm. This demonstrates the practical cost of discarding the other probabilities in this experiment. It does not establish that mix-BCE training, temperature changes, or another soft architecture would improve Stack7: those were not tested and must not be substituted for the declared primary after seeing the result.

## What the routers actually selected

Canonical source order is SigLIP-current, DINO-current, stat-current, ConvNeXt-base, ConvNeXt-run-a, ConvNeXt-geometry, ConvNeXt-run-b. These pooled counts sum to8964 in every column:

| Source | Score-only42 | Score-only43 | Context42 | Context43 |
|---|---:|---:|---:|---:|
| SigLIP-current |909|922|2190|1519|
| DINO-current |0|0|1745|1745|
| stat-current |3493|3529|796|794|
| ConvNeXt-base |1007|878|1092|1099|
| ConvNeXt-run-a |1139|1158|1023|1414|
| ConvNeXt-geometry |1136|1147|401|503|
| ConvNeXt-run-b |1280|1330|1717|1890|

**Global hard selects stat-current, index2, on every object, in all three outer folds and both seeds.** The analytic dev expected-BCE minimizer is also index2 in all outers. Its dev BCE is `.305280/.293229/.305188`. Therefore a failure of the trained global argmax to reach the intended fixed-expert action does not explain the dynamic-router comparison. However, this is the best fixed expert **by uncalibrated dev BCE**, not by held F1 or by individually calibrated expert performance; it should not be called the strongest possible single-expert baseline.

Mean held routing entropy is approximately `.535/.540` for score-only and `.221/.248` for context; mean top1−top2 margin `.637/.641` and `.838/.818`, respectively. Context uses every source and confidently varies its choices across objects. It has not collapsed to a constant expert. Mean margins cannot rule out a small problematic near-tie subset: exact checkpoint/source-index replay remains the independent auditor's task.

These counts show learned conditional behavior, not semantic specialization. For example, DINO being selected only with context does not by itself establish a geometry-specific DINO competence. No label-conditioned source reliability analysis or causal intervention was performed in this review.

## Repairs cost more than they return

| Method | TP | FP | FN | Stack7 errors rescued | Previously correct Stack7 answers lost |
|---|---:|---:|---:|---:|---:|
| Stack7 |1038|467|334|0|0|
| Global hard |994|894|378|317|788|
| Score-only hard42 |958|566|414|255|434|
| Score-only hard43 |954|561|418|251|429|
| Context hard42 |969|514|403|208|324|
| Context hard43 |996|578|376|194|347|
| Global soft42 |981|405|391|135|130|
| Global soft43 |979|398|393|134|124|

Context hard makes fewer total mistakes than score-only hard, but compared with Stack7 it both loses truegood and creates additional falsegood. Its extra116/153 total errors exactly agree with lost-minus-rescued counts. There are real repairs, but they are not selectively safe enough to justify replacement.

Global soft is a useful metric warning: it rescues more errors than it creates, yet F1 falls. It removes62/69 falsegood while losing57/59 truegood; binary error count is not the challenge objective. Nor can rescued errors be divided by the old638/801 oracle as a measure of successful learning: that oracle used different calibrated/reconciled actions and could preserve the Stack7 answer.

## Learning, confidence, and shift: what is supported

**Supported:** matching controls show benefit from conditional score input over a single fixed BCE-minimizing action. Additional context has a positive pooled hard-F1 point estimate on both seeds and increases pooled hard quality AP from `.714817/.711820` to `.727988/.727127`. These are limited signs of generalizing information use within this recipe, not merely a reduction of training loss.

**Also supported:** context's raw hard logloss is worse: `.373011/.373621` versus score-only `.318456/.322016`, global soft `.205052/.204981`, and Stack7 `.196313`. Context raw hard AP remains far below Stack7 `.796848`. The primary failure therefore cannot be explained only by one bad calibrated decision threshold: the retained score ranking is also worse than the strong baseline. A better AP alongside worse logloss relative to score-only is consistent with harmful confidence/extreme selected probabilities, but does not isolate miscalibration from wrong source selection or overfitting.

Training loss falls markedly, especially with context: its logged first-to-last epoch values are approximately `.328→.133`, `.313→.141`, `.335→.153` for42 and `.334→.109`, `.333→.142`, `.339→.158` for43. These logs average online minibatch **expected expert BCE**; the reported held hard logloss uses a different action and checkpoint evaluation. Their difference is not a clean measured generalization gap. Do not quote it as a calibrated overfitting estimate.

**Not isolated:** how much loss is caused by inner-OOF→dev-refit shift. The fit roles and producer training sizes differ by construction. The current result does not provide a matched intervention retaining one role's producers while changing only their confidence scale, nor a fixed-model role-wise analysis that separates sample composition from source retraining. Poor transfer may involve that shift, expected-BCE/F1 mismatch, finite data, high-dimensional context, selection errors, and calibration. Assigning a percentage or claiming one dominant cause would invent evidence.

The expected expert BCE objective compares raw confidence: for a positive label its per-row optimum is the largest source probability, for a negative label the smallest. Thus sharp confident routing is partly an intended property of the objective. Changing to calibrated source probabilities or another loss would define a new experiment, not repair a proven implementation bug.

## Could a next branch retain Stack7 as an action or fallback?

**Yes, as a distinct principled question; not as a posthoc rescue of this run.** The current seven-action space forces replacement even when Stack7 combines sources better. A new selective-correction branch should retain a defined do-nothing/Stack7 action, and learn when replacement is beneficial on honest training predictions. Its prior is preservation of the strong baseline, not the false assumption that any disagreement needs correction. A Stack7 fallback does not guarantee improvement: the decision to override can still be wrong, as the repairs/losses show.

The main prerequisite is data lineage. Do not feed the Stack7 meta model's own-dev in-sample outputs to a new gate as if they were honest eighth-expert OOF predictions. Simply cross-fitting the meta layer over previously assembled OOF rows may still allow held-subfold labels to influence producer models generating meta-training features. Full pipeline exclusion must be verified, not inferred from the last learner's row exclusion.

A bounded alternative avoiding new producer GPU fits is to predefine a fresh role split **inside each existing outer-cal**: one part for a small selector and another for thresholds. Existing own-dev-refit producers and the raw Stack7 meta model exclude both parts from their supervised fits. Fit the new selector only on the first part; calibrate its output and a matched Stack7 baseline only on the second; retain outer-held for evaluation. Existing full-cal quality thresholds/reconciliation cannot be used as supposedly label-free training features. This uses fewer gate-training/calibration objects, changes the protocol, and may be underpowered; the matched recalibrated Stack7 control and original frozen Stack7 reference must both be reported. No partition or thresholds should be chosen from current held repair patterns.

This is a possible future protocol, not authorization to implement it here and not evidence that it will exceed14.252818. First finish the independent audit of this run. Keep the negative primary result intact and the evidence that context helps within the weaker hard-selector family; report to the user that expert selection was learned and tested, but the best ensemble remains unchanged.

Sources: [producer results](output/results.json), [analytic fixed expert](output/analytic_global_expert_before_calibration.json), [training runs](output/training_runs_before_calibration.json), [input lineage manifest](output/inputs_before_labels.json), [fixed config](config.json), [prefit review](ADVERSARIAL_REVIEW.md). Independent numerical audit was still in progress at this review's completion.
