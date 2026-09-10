# Adversarial outcome: deliver the new exploratory quality candidate

2026-09-10. Reviewed the actual full-refit source, configuration, teacher/calibration roles and [completed results](output/results.json). Independently read both CSVs and recomputed the new file SHA and column-change counts. No model training or inference was performed by this reviewer. Independent model replay was still being finalized separately; its PASS is not claimed here.

**Decision: support delivery of this genuinely new experimental submission for leaderboard testing.** This is a small, explicitly posthoc quality candidate, not a demonstrated new best leaderboard model. No further blend/seed/calibration search is requested before delivery; finish the already assigned replay verification and provide the new file.

## Concrete artifact and completed work

- Full student refit used all8964 training objects, original KD40 seed43,5640 optimizer updates, and completed in66.869s. The producer saved the checkpoint and reported exact saved-model CPU probability replay.
- New file: [output/submission.csv](output/submission.csv),669 rows, canonical ID order and11 binary targets.
- SHA256 physically recomputed in this review: **`0a9625a3ab5294f56684c635abf16021069956f5283a6122a8837b8ada76223f`**.
- Compared with the old `b158856d899c637cff7728d6ef8c53b9941af14b670ada1d134fb4ab3a33dab3` CSV, there are **six changed quality cells and zero changes in all6690 defect cells**. IDs and column order agree.
- All six quality changes are0→1; predicted good count increases136→142. These are changed predictions, not six verified corrections: test labels are unavailable.

This satisfies the request for an actual new candidate, rather than a renamed copy of the previous submission.

## Local evidence and the selection limitation

The existing nested development result for the selected seed43 quality-only recipe is **14.303962 versus Stack7 14.252818**, delta **+0.051144**. Per-outer deltas are **+0.153709/+0.021928/+0.001572**. Combined outer1+2 delta is approximately+0.013173. These modest positive point estimates justify trying the concrete candidate, without a promise of transfer.

Seed43 was selected **after** inspecting results. The prespecified mean42/43 primary had failed: pooled−0.033254; seed42 was−0.047930. Preserve that failed primary and label this new run as exploratory posthoc selection. The seed43 conditional95% interval **[−0.018641,+0.118771]** includes0; it also does not include the uncertainty of this selection or a new full-data refit. Neither the positive three-fold signs nor the small interval should be called independent confirmation.

Local quality TP changed1038→1037 and FP467→445. In the new test export, however, quality changes only add six good predictions. The local false-positive reduction is **not** the observed mechanism of these six test changes. Do not extrapolate the direction of the local confusion-matrix change to test, or claim the six additions restore missed good objects without labels.

## Production calibration and teacher separation

The source uses the final Stack7 meta model over8964 base-producer OOF rows to create temperature2 teacher targets. That meta layer is in-sample on its training labels. This is explicitly recorded and acceptable **for the student's training targets**; it is not presented as independent teacher evaluation or used to calibrate the final student.

Deployment quality calibration instead mixes the old full-refit Stack7 **meta-crossfit raw** probabilities with KD seed43 **own-outer-held OOF raw** probabilities at fixed weights `.8/.2`. The code verifies that refitting the unchanged baseline calibration inputs reproduces the old production recipe. The new quality rule/threshold is fit on these saved calibration inputs, never on final-student predictions over its own8964 training rows. Its role is deployment calibration, not a new local validation score; the inherited meta-crossfit construction should not be relabelled as a newly fully nested validation study.

At test time, the complete11-column quality-side mixture is formed from actual full-refit Stack7 probabilities and the new full8964 student's raw probabilities. Quality reconciliation can therefore use all11 mixed scores, while the final10 defect bits are copied from the original CSV exactly. This matches the stated quality-only intervention and preserves the valuable existing defect block.

Calibration crosses the standard OOF-to-full-refit distribution change; replay of the old recipe verifies lineage and implementation, not guaranteed quality calibration on a newly refitted student. That transfer risk is appropriate to disclose, not a reason to launch another search before testing this already prepared artifact.

## Final communication and next action

Deliver the new CSV as **“experimental quality candidate; local development +0.05114, six changed quality predictions, defects unchanged; leaderboard score not yet known.”** Do not call14.303962 the measured score of the full8964-refit model or claim it has beaten the old LB14.59367. Keep the old best CSV as reference, while giving the user this different candidate to evaluate.

Later direct-quality/baseline-rule diagnostics are not used to replace the already selected export. No strongest-looking alternative, new seed, or rescue threshold is selected in this outcome review. The next informative result is the leaderboard evaluation of SHA `0a9625a3…`, not another repeated local selection loop.
