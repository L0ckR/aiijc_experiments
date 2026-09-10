# PointNeXt frozen5890: adversarial terminal decision

2026-09-10. Read-only interpretation of the six completed frozen predictions, their original calibration recipes, source-screen results and completed numerical audit. No probabilities, thresholds, recipes or models were changed; no new fits or alternative calibrated scores were computed.

**Decision: this fixed PointNeXt fusion recipe failed transfer and should not be promoted, fully refitted or expanded at present.** Preserve the real positive 1021-object screen results and all artifacts. On the additional 5890 objects, beating the weakened mean arm does not establish value over the zero-source model. Both ranking and saved decision-rule transport contribute evidence against a simple threshold-only explanation.

## Numerical evidence is now complete

`independent_audit/results.json` exists with `status: passed`, SHA `827cba1a1a7aebe7bc12cf6f3396f00cec083e97173a45d2c2a1f73aa74a755a`. I read the result and actual audit assertions. All six checkpoints replay all5890 raw predictions and the64 known calibration rows exactly; original-recipe binaries match exactly. The audit verifies pinned lineage/IDs, frozen pre-label hashes, saved preprocessing, all confusion counts, raw/reconciled AP and manual NumPy F1/score. Aggregate score arithmetic differs only at floating-point roundoff. Its normalizer is the producer's shared helper; this is not an independently reimplemented normalization audit, and the report correctly states that limitation.

Primary `output/results.json` SHA: `206f2d4b4eac8d40ff7bbf3d8af8db919b2c8e7b488665f4a9aa6de158133267`. Audit source SHA: `9e2bc8c1038a771e8b5ac80d0720f66dfd15e2a5fa6d9e94684feaa7836597eb`.

| Comparison | Seed42 score delta | Conditional95% interval | Seed43 score delta | Conditional95% interval |
|---|---:|---|---:|---|
| mean − zero | −0.287538 | [−0.488058, −0.080824] | −0.273680 | [−0.461146, −0.096802] |
| local − zero | −0.050610 | [−0.245323, +0.142603] | −0.264758 | [−0.474838, −0.074845] |
| local − mean | +0.236929 | [+0.102989, +0.370654] | +0.008922 | [−0.132337, +0.133921] |

These are 2000-resample paired intervals conditional on these fixed predictions and the reused development population. They do not account for the full experiment search or establish universal harm from PointNeXt. Local has not demonstrated improvement over zero here: one seed is uncertain around zero and the other negative. Its first-seed advantage over mean remains a valid narrower result.

## The loss is concentrated in quality; no stable defect-only escape is established

| Arm versus zero | Seed42 quality points | Seed42 defect points | Seed43 quality points | Seed43 defect points |
|---|---:|---:|---:|---:|
| mean | −0.293193 | +0.005655 | −0.197248 | −0.076433 |
| local | −0.126328 | +0.075718 | −0.183973 | −0.080785 |

Local quality TP/FP/FN are **548/250/353** versus zero **588/299/313** for seed42, and **552/242/349** versus **657/404/244** for seed43. It reduces false positives but misses40/105 additional good objects. Precision rises, while recall falls from **65.26% to60.82%** and **72.92% to61.27%**; the resulting F1 is lower in both seeds. Mean similarly loses68/85 true positives. This is the observed precision/recall tradeoff, not evidence that blindly lowering thresholds would improve unseen data.

The positive local defect contribution is not reproduced by the other seed. Per-label signals remain mixed: intersection/simple raw AP improve in both local seeds, but lowpoly/noisy/partial raw AP fall in both; simple F1 is mixed. These observations do not warrant selecting convenient labels for an expert or splicing zero quality onto local defects after examining this set.

## A threshold-only rescue is contradicted by the existing ranking diagnostics

Relative to zero, local **raw quality AP** falls **−0.010610 / −0.004124**. Mean changes **−0.005341 / +0.000414**. A scalar threshold adjustment cannot change raw AP, so the local failure already includes a ranking component. The raw AP deltas themselves have no separate confidence intervals here; do not overstate their statistical certainty.

The fixed product reconciliation also worsens point-model quality ranking. Raw→reconciled AP changes are local **−0.009518 / −0.012827**, mean **−0.011023 / −0.022197**, and zero **−0.000860 / −0.004938**. For mean seed43, nearly unchanged raw quality AP combined with the larger reconciled drop is especially consistent with poor transfer of the defect-to-quality rule. Nevertheless, removing reconciliation is a new post-result decision, not a demonstrated score recovery. Reconciliation changes ordering; its AP effect must not be described as merely a shifted binary threshold.

The good-label prevalence is almost identical: **157/1021=15.377%** in the original screen and **901/5890=15.297%** in the extension. A changed global good prior alone therefore does not explain the collapse. These summaries cannot separately identify feature distribution shift, sample variability, head overfit and calibration-selection variance as causes. Exact replay supports computational correctness; it does not eliminate those statistical explanations.

## Bounded next action

Close this recipe's escalation branch and use the already running SupCon result and the large-DINO evidence for the next model decision. No further PointNeXt training, full refit or recalibration is justified by these artifacts. The completed raw/reconciled decomposition already gives a useful calibration diagnosis; it need not trigger another search to rescue the candidate.

If calibration stability becomes a separate future task, it should be designed on calibration-only data and applied symmetrically to all controls, with a new explicit evaluation protocol. This review neither runs nor selects such a correction. In particular, the5890 labels must not now determine alpha, thresholds, a seed or a defect subset.

Retain the prior source-positive screen deltas local−zero **+0.548708/+0.304886** and mean−zero **+0.231542/+0.305265**. The extension changes the promotion decision; it does not erase those measured results or prove that all native point features are useless. The single-model>19 goal remains unmet.
