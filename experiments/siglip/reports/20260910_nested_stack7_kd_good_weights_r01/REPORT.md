# Compensated weighting of teacher-disagreed good examples

Six fixed joint11 KD student fits completed in325.42seconds. Only hard-quality coefficients changed: difficult truegood rows received2; other truegood rows compensated to preserve the total positive coefficient sum. All explicit defect-hard and soft-KD coefficients remained unchanged, while shared parameters could affect every output.

| Seed | Original KD | Weighted KD | Score change | Quality points | Defect points |
|---|---:|---:|---:|---:|---:|
|42|13.921632|13.882659|−0.038973|−0.049027|+0.010054|
|43|13.865476|13.977721|+0.112245|+0.059772|+0.052473|

Independent CPU audit passed in23.00seconds: all six full raw replays were exact, all binaries and three weight maps matched, and calibration/manual counts/F1/AP were verified. Conditional2000-replicate intervals for total change are[−0.121709,+0.047732] and[+0.017301,+0.214246]. These condition on fixed predictions and reused outer splits; they do not cover model/recipe selection uncertainty or LB.

The intended recall mechanism did not appear. Truegood TP decreased1065→1023 and1024→985, while falsegood FP decreased591→534 and525→429. Seed43's F1 gain comes from improved precision despite lower recall. Raw quality AP decreased in every outer/seed comparison, and pooled AP declined.775729→.771404 and.777900→.772927.

Defect point estimates remain worth recording: pooled gains+.010054/+.052473, positive in five of six outer/seed blocks. They do not justify silently splicing outputs or choosing seed43. Preserve the original successful KD branch and all weighted checkpoints; do not escalate this exact weighting recipe into a multiplier/cutoff sweep. The matched GPU backbone adaptation continues independently.

Primary measurements: output/results.json, keys pooled_outer_held, per_outer and comparisons. Independent evidence: independent_audit/results.json. Initial/order/geometry lineage is tied to the audited original runs in metric_review/FINAL_INPUT_CHECK.json.
