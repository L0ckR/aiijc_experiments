# Train-only quality-negative strata gate: reject promotion

Fixed factor 2 for quality-negative objects containing simple, lowpoly or noisy did not improve the competition score consistently. The mean paired delta was −0.1788985. Both factor-1 controls exactly reproduced the historical metric-BCE screen scores.

| Seed | Factor 1 control | Factor 2 candidate | Score delta | Quality AP delta |
|---|---:|---:|---:|---:|
| 42 | 13.325875 | 12.913828 | −0.412047 | +0.002155 |
| 43 | 13.619748 | 13.673999 | +0.054250 | +0.001284 |

The candidate changed only the quality-negative loss weights. Among 1,319 training negatives, 907 belonged to the selected stratum. Raw weights 2/1 were divided by the training-negative population mean 1.687642, yielding effective weights approximately 1.18509/0.59254. The negative weight sum stayed 1,319 and all 234 positives retained weight 1. Other ten label losses were unchanged. A shared neural head can nevertheless change their predictions through shared parameters.

The four runs used the same frozen six-view SigLIP 2304 descriptors, selected geometry, model initialization per seed, training order, metric BCE, positive weights, AdamW, cosine schedule, eight epochs and batch size 64. The manifest retained 1,553 training objects from original fold 2 and disjoint calibration/screen objects from fold 1. All fitted weights/scalers used training rows only; standard calibration used calibration rows only. CPU execution used two threads and finished in 28.2 seconds. No GPU, additional factor, seed or threshold sweep was used.

Prior quality-label weighting and quality-balanced sampling experiments did not test this population-normalized within-negative reallocation. Four unit tests passed, covering factor-1 loss/gradient equivalence, negative budget preservation, unchanged other label losses and positives, population rather than batch normalization, and edge cases. Independent review by cpu_experiments found no blocking protocol or implementation defect.

The motivating 78.3% false-positive share must be compared with prevalence: this stratum already accounts for 69.72% (1,775/2,546) of all fold-0 negatives; training prevalence is 68.76%, calibration 71.19%, and screen 70.60%. Thus the concentration of errors is moderately enriched, not evidence of a rare catastrophic subgroup. These prevalence calculations are post-hoc interpretation and did not fit weights or choose factors. The hypothesis used a fold-0 error audit, the development screen has been reused, and historical feature selection already used fold 1; this is not a pristine holdout result.

Decision: stop this weighting branch. Tiny quality-AP increases do not compensate for the unstable, negative-average score result. Do not promote to GPU training or claim progress toward score 19.

Artifacts: `reports/single19_quality_strata_gate/{manifest,results,paired_audit}.json`; saved per-run NPZ predictions include IDs, labels, calibration thresholds and quality blend parameters. Implementation: `src/single19_quality_strata.py`, `scripts/single19_quality_strata_gate.py`; tests: `tests/test_single19_quality_strata.py`.
