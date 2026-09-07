# SigLIP full-OOF diagnostics r01

The assembled SigLIP OOF contains exactly all 8964 unique train IDs and 11 finite probabilities. Each of its three component CSVs contains exactly its assigned original fold and is byte-for-value identical to the corresponding rows in the assembly.

Raw ranking is measured without fitting. Cross-calibration uses one fixed `MultilabelStratifiedKFold(3, shuffle=True, random_state=2026)` partition: alpha, quality rule, and all thresholds are optimized only on each two-thirds calibration set and applied to its disjoint held third. Every row is held exactly once. Reported per-partition deficit weights use only that held partition's support. Pooled deficits use pooled evaluation support and do not enter calibration.

## Cross-calibrated result

- Score: **14.189070**
- Quality F1: **0.724101**
- Support-weighted defect F1: **0.694806**
- Quality errors: 420 FP / 355 FN; quality deficit from a perfect score is **2.758989** points.

| Label | Pooled AUROC | Pooled AP | AP folds 0/1/2 | Crosscal F1 | FP/FN | Score deficit |
|---|---:|---:|---|---:|---:|---:|
| abstract | .9602 | .8002 | .7996/.7998/.8174 | .7691 | 368/218 | .2969 |
| artifacts | .8677 | .2799 | .3188/.3029/.3080 | .3325 | 603/228 | .3127 |
| intersection | .8634 | .0671 | .0714/.0618/.1294 | .1475 | 232/80 | .0982 |
| lowpoly | .9206 | .7155 | .7181/.7195/.7584 | .6573 | 515/313 | .4086 |
| noisy | .9623 | .9247 | .9223/.9259/.9306 | .8508 | 378/382 | .4096 |
| open | .8050 | .2800 | .2890/.3000/.2677 | .3106 | 446/362 | .4040 |
| partial | .9456 | .6632 | .6598/.6570/.6797 | .6041 | 130/157 | .1603 |
| scale | .9337 | .2506 | .2920/.2483/.2614 | .2913 | 110/70 | .0817 |
| set | .9371 | .7255 | .7529/.7169/.7284 | .6698 | 329/299 | .3329 |
| simple | .9377 | .8140 | .8358/.7981/.8162 | .7368 | 689/402 | .5469 |
| quality | .9519 | .7906 | .7923/.8131/.7795 | .7241 | 420/355 | 2.7590 |

## Actionable uncertainty

Ranking is much more stable than raw thresholds for several important labels. Quality AUROC range across original folds is `.0062`, while its same-fold descriptive threshold is `.3342/.5019/.6483` (range `.3140`). Abstract AUROC range is only `.0004`, while its threshold range is `.3824`. Simple has AUROC range `.0095` and threshold range `.3476`. Scale has the largest threshold range `.4392`; intersection has the largest AP range `.0676` and very low pooled AP `.0671`.

This suggests two different next questions. For quality/abstract/simple, a future outer-fold-isolated experiment should test train-only probability-scale normalization or calibration before changing representation. For intersection and scale, weak or variable precision ranking remains the larger uncertainty. These are hypotheses from diagnostics, not selected improvements.

## Source heterogeneity and limits

All three sources use a 40-epoch BCE attention head with seed 42, followed by three BCE fine-tune epochs of the last four blocks. Fold0 fine-tuning used default grad scale 65536, while folds1/2 used 1024. Fold1's frozen-head config records CPU; folds0/2 record CUDA. Fold1 also remains under `models_research`; that path difference is storage provenance, not scientific protocol heterogeneity.

More consequentially, every head and fine-tune checkpoint was selected on the same original fold whose probabilities it supplies. Each row was excluded from gradient fitting, but model selection is not nested. The pooled OOF therefore supports descriptive diagnostics and later development work; it is not an unbiased source-crossfit estimate, independent validation, or an LB estimate.
