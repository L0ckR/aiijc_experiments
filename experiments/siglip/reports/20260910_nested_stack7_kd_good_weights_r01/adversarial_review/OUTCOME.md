# Compensated hard-good weights: outcome decision

2026-09-10. Read-only interpretation of the completed producer and the prior `20260910_kd_good_error_profiles_r02/WEIGHTING_CRITIQUE.md`. No new predictions, calibration, fits or shared edits. Primary source: `output/results.json`, SHA `f87d0d52889bf2388fa3da0bcccc5c3b388ed931553505ef758f3607cdadb1f1`. Six fits completed in325.420 seconds. **Independent replay/metric audit completed PASS**, confirmed by root from `independent_audit/results.json`: exit0 in23.0036 seconds, all six raw replays exactly zero error, all binaries and weight maps exact, and manual metrics/AP/calibration verified. This documentation update introduces no new execution or review round; reproducibility does not change the mixed effect below.

**Decision: stop escalation of this exact weighting recipe, retain its partial observations, and keep the original unmodified KD students as the current stable branch. Do not select seed43, splice defect outputs or change the GPU continuation's supervision on the strength of this mixed result.** This follows the predeclared response to mixed evidence; it does not discard original KD or claim every possible weighting method is useless.

| Seed | Original KD | Weighted KD | Full-score delta | Quality points | Defect points |
|---|---:|---:|---:|---:|---:|
| 42 | 13.921632 | 13.882659 | −0.038973 | −0.049027 | +0.010054 |
| 43 | 13.865476 | 13.977721 | +0.112245 | +0.059772 | +0.052473 |

Producer conditional95% intervals are **[−0.121709,+0.047732]** for seed42 and **[+0.017301,+0.214246]** for seed43. All three seed43 outer totals improve; only outer0 improves for seed42. The negative seed42 estimate is not established universal harm, and the positive seed43 outcome is real evidence worth retaining. Neither choosing that seed nor averaging away the failed consistency criterion would demonstrate a robust replacement.

## The intended good-recovery mechanism did not appear

Raw quality AP falls **in all six outer×seed comparisons**. Pooled values fall from **0.775729 to0.771404** and **0.777900 to0.772927**. This contradicts an explanation that the intervention improved quality ranking and merely encountered an unfortunate threshold in seed42. Calibration may contribute to the final F1 differences, but cannot be the sole explanation of the observed raw-ranking decline.

Quality TP changes **1065→1023** and **1024→985**, while FP changes **591→534** and **525→429**. Both endpoints therefore have fewer false-good predictions but also lower net good recall. Seed43's quality-F1 benefit arises from the larger reduction in false positives relative to lost true positives—not increased overall recovery of good objects. These aggregate counts do not establish which individual hard-good cohort was rescued or lost, but do not support the original net-recall motivation.

## Evidence to retain without promoting a new defect splice

The weighted defect block improves in both pooled seeds and in **five of six** outer×seed blocks. Pooled open-F1 increases by approximately **+0.010971/+0.027869**; several other defect endpoints improve, while others are mixed. This is a useful observation that changing one quality-loss element can influence shared defect learning. It does not establish a stable general-purpose defect expert: the effect is small, one outer block declines, per-label ranking changes are mixed, and no independent block-specific uncertainty claim is provided here.

Preserve all six checkpoints, calibrated outputs, full/block contrasts and this result in the experiment history. The original KD improvement remains **+0.648496/+0.504307 versus matched hard training**, with its separate completed audit and profile-control evidence unchanged. That branch is not invalidated by an unsuccessful modification.

No further cutoff, multiplier, compensation, seed or epoch sweep is justified by this completed contrast. The already planned matched backbone-adaptation comparison remains the better-prioritized experiment. The completed independent audit confirms the recorded result and intervals; no additional review or experiment round is requested by this note.
