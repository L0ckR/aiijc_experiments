# Fundamental pipeline audit

The target order, platform schema, and 10/10 score implementation are correct. Train has 8,964/8,964 rows satisfying `quality = no predicted defects` in ground truth, and the selected 669-row submission has unique IDs and binary outputs. The audit found no label permutation, metric-weight, or image train/test preprocessing bug in the full-refit path.

The actionable loss is stale calibration. `outputs/full_refit/calibration.json` was fitted on the same 3,003 fold-0 rows used for historical selection and then transferred as absolute probability thresholds to models refitted on all 8,964 rows. The now-complete full OOF SigLIP and DINO files cover all 8,964 labels, but the selected LB pipeline never refreshed its thresholds from them.

On the exact completed 50/50 OOF blend, the stale recipe scores **14.454364**. Refitting alpha/rule/thresholds on the full OOF probabilities scores **14.506717**, a same-row delta of **+0.052353**. The stale recipe varies from 14.601127 on fold 0 to 14.286868 on fold 2, confirming material calibration sensitivity. Split-isolated cross-calibration is 14.335587, so +0.052353 must not be presented as independent validation or predicted LB lift.

The practical remedy needs no training or GPU: fit and freeze a new all-OOF recipe from the completed OOF files, apply it to the existing full-refit test probabilities, retain the current best quality block, and export a new versioned candidate. Preserve the LB-best CSV. This closes an avoidable artifact mismatch; leaderboard validation is still required to know whether it transfers.

The best submission has 36 hard quality/defect contradictions (34 predicted quality-positive with a predicted defect, two quality-negative with no predicted defect). This is not itself an error because hard forcing propagates defect mistakes and has already been unstable locally.

A concurrent seven-source stacking screen has a blocking baseline mismatch: its `.45/.45/.10` control applies stat probabilities to all 11 labels, while the 14.583071 reference applies stat only to the ten defects and keeps quality at `.50/.50` SigLIP/DINO. Its reported +0.161304/+0.140636 deltas therefore do not establish improvement over the actual LB-best recipe. The CPU comparison must be rerun with the exact blockwise control before promotion.
