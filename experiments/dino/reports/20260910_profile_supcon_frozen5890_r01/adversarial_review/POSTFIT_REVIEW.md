# SupCon frozen5890: adversarial next-priority decision

2026-09-10. Read-only interpretation of the completed four-model producer. No new fit, threshold, prediction, splice or label selection was made. Primary result SHA: `d5c8a6e994a4fa4c472c5ea15b8b5e54af943f48623ce08c2aa5a74e990fea8f`.

**Decision: preserve the weak positive defect observation and stop escalation of this exact SupCon recipe. Prioritize a bounded training-duration experiment on the larger DINO regime instead.** SupCon has not demonstrated a substantial standalone improvement, and its small frozen defect effect is not a reason to spend another full GPU run on it.

| SupCon minus matched two-forward BCE | Seed42 | Seed43 |
|---|---:|---:|
| Original1021 total score | +0.143080 | −0.090984 |
| Extended5890 total score | +0.092006 | −0.006033 |
| Original1021 defect points | +0.089577 | +0.088546 |
| Extended5890 defect points | +0.021191 | +0.027451 |
| Extended5890 quality points | +0.070815 | −0.033483 |

The direction of weighted-defect F1 survives for both seeds on a disjoint population of objects. That is useful evidence to retain, unlike the PointNeXt transfer reversal. However, the contribution is only approximately one-quarter to one-third of the screen estimate. Both seeds are still trained on the same examples, and the5890 labels have project history. “Small positive fixed-transfer observation” is supported; “stable large improvement” or a successful single-model promotion is not.

The BCE-quality/SupCon-defect binaries score **13.031962/13.076118**, exactly reflecting those defect contributions above BCE **13.010771/13.048668**. This is the existing two-model decomposition, not another independent experimental success or the single eleven-output goal. The full SupCon models score **13.102776/13.042635**.

The quality difference also has a concrete small-error interpretation: seed42 gains34 true good decisions and48 false good decisions; seed43 gains no true good decisions and adds9 false positives. Raw quality AP improves only **+0.003916/+0.000512**. These results do not justify another calibration rescue or selective preservation of only the better seed. Per-defect movements remain heterogeneous, including partial F1 gains with raw partial AP losses in both seeds; do not infer that every defect acquired a better representation.

## Reproducibility status

The producer is terminal and reports all four known64 exact replays, frozen original recipes, and outputs saved before extended target access. It took2.296 seconds; the preceding four-fit experiment took133.778 seconds. The new `independent_audit/results.json` was **not yet present at review close**, so extended numerical audit PASS and uncertainty intervals are not claimed here. The prior1521-row training-run audit passed. Pending numerical replay and effect size are separate issues: successful reproduction will not by itself turn these small mixed effects into a promotion.

## One concrete next experiment, not a new search

Use the existing **last4 DINO, train5461/cal500/held3003** regime. Run only seeds42/43 for a fixed **six-image-epoch** recipe, starting from each saved forty-epoch warm head and the same pretrained backbone/scaler/IDs, and compare against the saved three-epoch last4 endpoints. Predeclare the corresponding cosine schedule over six epochs, learning rates and final endpoint; preserve the existing image orders for the first three epochs and deterministically predeclare the next three. This yields4098 optimizer updates per new fit. Do not add all12, SupCon, new data sources, new calibration families or intermediate held-score selection to this contrast.

This is a new duration/schedule regime, **not exact optimizer continuation**: `scripts/train_dino_dense_depth_large.py:78` saves model state and update provenance but not optimizer/scheduler state. Do not describe loading that model with a fresh optimizer as an exact resume. Reuse the fixed cal500 procedure after all final raw predictions are frozen and keep both seeds on the same already-declared held3003 population. The existing controls need no repeat training if lineage and replay remain intact. The original held set is reused development, not pristine validation.

The rationale is the actual stronger evidence in `ANALYSIS.md` and `20260910_dino_dense_depth_large_r01/data_scaling_analysis/REPORT.md`: enlarging the DINO training regime produced same-held gains **+0.441373/+0.679411** for last4 and **+0.939105/+0.769329** for all12, with quality and weighted-defect terms improving in all four comparisons. Those observations confound more data, updates and refitted preprocessing; they do **not prove** that doubling duration on5461 will help. They nevertheless motivate this bounded optimization-budget test more strongly than scaling a SupCon defect contribution of0.02–0.03 points. The recent DINO reports and analysis contain no completed matched5461 three-versus-six-epoch contrast found in this bounded check.

Stop this proposed duration recipe if the paired full eleven-output outcome is negative or mixed; do not retrospectively choose an epoch, depth, seed or defect subset. If positive, retain it for an explicit later promotion decision. No automatic full8964 refit or submission is implied. Current evidence remains far from the single-model>19 goal.
