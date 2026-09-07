# Independent completed-result audit

PASS: all 17 records reproduce from saved predictions. Competition scores, per-label F1/AP, and summed score contributions match within 1e-12. Screen IDs and labels match the manifest/canonical source; every recorded source hash matches current bytes. The executed configuration correctly pins r03 cache SHA `f953307b68204d5e27fdff97fe078cf463f5a429c2891860508a83f0f00c0231`; the earlier prepared r02 pointer was replaced before execution and is not a runtime defect.

All quality-only blends preserve the ten baseline defect binaries exactly. All defect-only blends preserve baseline quality binaries exactly. Mixed candidates replay exactly from stored head probabilities, baseline probabilities, and saved calibration. Both selected baseline controls pass their saved expected scores. All three standalone heads use fixed train1553 fitting; scalers fit only train1553, calibration only cal500. No model refitting or additional selection was performed by this audit. Conditional bootstrap intervals are reported from the primary results, not independently redrawn here.

The retained 518-feature LR, fixed 10% quality-only branch yields:

| Seed | Score delta | Raw quality AP delta | Conditional 95% interval |
|---|---:|---:|---:|
| 42 | +0.02341137 | +0.02137027 | [-0.04858966, +0.10150631] |
| 43 | +0.14170040 | +0.01026035 | [-0.07084133, +0.38099278] |

This is useful positive quality evidence worth preserving. It is not independent replication: both seeds share training/calibration/screen objects, the same PAQA LR head, and historical screen reuse. Both score intervals include zero. Raw quality AP rises without a threshold, so the observation is not solely a lucky binary cutoff; it does not remove screen-selection bias. Quality F1 still depends on calibration and consistency fitting. The standalone heads remain materially below the SigLIP controls, and defect-only results do not support general replacement. No production promotion or leaderboard claim follows from this screen.

## One bounded next confirmation

Freeze only the 518-LR 10% quality branch. First reconstruct its exact fixed C=.1/balanced/liblinear head and train1553 StandardScaler from the frozen r03 cache, and save them: the benchmark did not persist fitted models/scalers. Require parity against actually stored screen1021 PAQA raw probabilities (atol1e-6), exact saved calibration recipes and binary outputs before new inference; no all3074 raw reference exists for this head. Use already recovered exact selected SigLIP42/43 heads, fixed geometry and matching feature sources, without retraining.

Extract label-blind PAQA features for original fold0 N3003 with the same upstream checkpoint/preprocessing/backend and preregistered approximate replay gate. Freeze predictions before reading fold0 labels. Apply the saved original cal500 recipe and fixed 90/10 probabilities for quality only, preserving all ten control defect binaries exactly. Report raw quality AP, quality F1/confusion, score delta and paired interval against each matched frozen baseline. Do not fit thresholds, weights or alpha on fold0. This costs approximately ten minutes of feature extraction at observed throughput; CPU replay/inference should be small.

Fold0 is outside this recipe's train/cal/screen but was used in prior project development; describe it as confirmation on additional objects, not pristine external validation. An optional separately declared production-binary comparator may splice only candidate quality into saved stat10 predictions, retaining production defects, without recalibration. Do not substitute a gain against the weaker frozen head for demonstrated production improvement. Upstream Objaverse overlap remains unknown.
