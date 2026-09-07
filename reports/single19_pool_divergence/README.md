# Pool divergence: calibration-sensitive; exact fold0 replay required

Existing three-way crosscal seed2026 reproduced both score deltas exactly. No new parameters/models or screen selection. All source hashes, rules/alphas/thresholds, prevalence and per-label results are in diagnostic.json. Logits are inverse-sigmoid of saved probabilities clipped1e-6, not replayed model preactivations.

| Fold | Comparison | Score delta | Quality F1 delta | Quality AP delta |
|---|---|---:|---:|---:|
| 0 | Pool epoch1 vs historical selected epoch2/best-of3 | -.292196 | -.020313 | -.001455 |
| 1 | Matched epoch1/horizon3 | +.144787 | +.011175 | +.001708 |

Validation quality prevalence15.218% vs15.447%; max absolute difference across11labels is0.396percentage points (noisy). Simple label-prior shift is not supported. Differences in object types/difficulty or label co-occurrence remain possible. Baseline qualityAP.792730 vs.834484 differs materially, but epoch selection also differs, preventing a controlled distribution comparison.

| Label | Prev fold0 | Prev fold1 | F1 delta0 | AP delta0 | F1 delta1 | AP delta1 |
|---|---:|---:|---:|---:|---:|---:|
| abstract | 0.13253 | 0.13423 | +0.00816 | +0.00039 | +0.01198 | -0.00425 |
| artifacts | 0.04829 | 0.04890 | -0.04315 | -0.03462 | -0.00462 | +0.00029 |
| intersection | 0.01166 | 0.01214 | +0.03114 | -0.00764 | +0.00000 | -0.00192 |
| lowpoly | 0.12288 | 0.12445 | -0.00830 | -0.01008 | +0.01645 | -0.00187 |
| noisy | 0.28272 | 0.28668 | -0.00646 | -0.00011 | +0.00047 | +0.00050 |
| open | 0.06027 | 0.06138 | -0.05793 | +0.00429 | -0.00090 | +0.00077 |
| partial | 0.04196 | 0.04216 | -0.00303 | -0.00355 | +0.01867 | -0.00562 |
| scale | 0.01199 | 0.01214 | -0.07848 | +0.00010 | -0.01283 | -0.00492 |
| set | 0.10390 | 0.10523 | +0.00385 | -0.00323 | -0.00392 | -0.00152 |
| simple | 0.21412 | 0.21686 | -0.00715 | -0.00247 | -0.00128 | +0.00015 |
| quality | 0.15218 | 0.15447 | -0.02031 | -0.00145 | +0.01118 | +0.00171 |

Quality explains-.203127 of fold0 score loss and+.111751 of fold1 gain; weighted defects contribute-.089068/+.033036. Fold0 quality loses23 true positives while avoiding15 false positives; fold1 gains7 true positives and avoids2 false positives. AP barely changes relative to thresholded F1.

Fold1 quality rank correlation baseline/pool is.999160, mean absolute logit change.141933; fold0 values.954833 and1.220538. Fold0 positive mean logits fall.321986, negative mean logits rise.871380, consistent with an epoch1/epoch2 confidence difference but not proof of that cause. Unequal epochs prevent attributing this to unstable pool training. Fold1 mean logit shift only+.031765.

| Quality calibration | Baseline thresholds | Pool thresholds |
|---|---|---|
| Fold0 | .241936 / .390550 / .424461 | .474085 / .428736 / .425635 |
| Fold1 | .845668 / .760284 / .511475 | .796617 / .755752 / .808944 |

Thresholds operate on adjusted quality probabilities: fold0 alphas.25/.90/1.00 become1.00/.50/.75; fold1.95/.75/.45 become.75/.85/.95, with product/max rule changes. Threshold shifts alone therefore are not raw-logit decision shifts. These are exact existing-protocol replays, not new optimization. Fold0 open F1-.05793 despite AP+.00429 and scale F1-.07848 despite approximately unchanged AP reinforce calibration sensitivity. Artifacts AP-.03462 is a real ranking loss in this unequal-epoch comparison.

## Decision

Finish only the already authorized exact fold0 epoch1 no-pool replay, against the frozen pool epoch1 snapshot, same crosscal. Do not select another epoch or retune the protocol to rescue the idea. If matched fold0 score delta is nonpositive or qualityAP declines, stop promotion: the predeclared independent replication criterion fails. A third seed/fold merely to seek a positive result is not justified. If matched fold0 score improves and AP is nondecreasing, report both folds and paired uncertainty; this still does not demonstrate a path to19.

Current evidence supports calibration/epoch sensitivity. It does not prove either a label-distribution explanation or numerical training instability.
