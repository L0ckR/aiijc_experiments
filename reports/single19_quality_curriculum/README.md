# One-shot hard-error quality curriculum: reject

No earlier warmup-error mining run was found. This differs from static defect-stratum weighting and online ASL: after exactly2epochs, only train1553 predictions select the worst quarter of actual quality FP/FN at fixed probability0.5. Rawweight2 is normalized separately within positive and negative train populations; weights are fixed for the remaining6epochs. Control performs identical mining with weights1.

| Seed | Control score | Curriculum score | Control QF1 | Curriculum QF1 | Control QAP | Curriculum QAP | Mined FP/FN |
|---|---:|---:|---:|---:|---:|---:|---|
| 42 | 13.325875 | 13.309796 | 0.677419 | 0.675497 | 0.740239 | 0.750816 | 18/9 |
| 43 | 13.619748 | 13.335236 | 0.698113 | 0.675585 | 0.752971 | 0.752619 | 27/5 |

Mean delta **-0.150296**, paired95% CI **[-0.38239770602918716, 0.038385316969692065]** (1000 fixed-calibration replicates). Both seed score/qualityF1 deltas negative; qualityAP mixed. **No promotion, factor/quantile sweep or GPU run.**

Matched architecture/seed/minibatches8epochs/batch64; warmup train probabilities byte-identical within seeds. Exact1553train/500calibration/1021screen; train-only data transformations/mining, calibration-only output thresholds/qualityrule.3CPUtests passed; saved metrics/AP and all hashes/miningweights independently replayed. Reused development screen is not an untouched holdout.

Artifacts/checkpoints/mined IDs and train probabilities: reports/single19_quality_curriculum/. Code: scripts/single19_quality_curriculum.py and src/single19_quality_curriculum.py. Machine review: reports/single19_quality_curriculum_review.json.
