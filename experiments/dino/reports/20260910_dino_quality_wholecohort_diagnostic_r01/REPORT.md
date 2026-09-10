# Whole-cohort quality diagnostic

Completed on all5890 existing extended rows:901true-good and4989bad. Every saved endpoint binary reconstructed exactly before label access. All16 combinations per seed retained; no contest score, fitting, ranking or selection.

Bit order: raw quality / raw ten defects / (alpha,rule) / quality threshold;0=depth4,1=depth12.

| Seed | Combination | TP | FP | FN | TN | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | 0000 | 641 | 408 | 260 | 4581 | 0.611058 | 0.711432 |
| 42 | 0001 | 518 | 244 | 383 | 4745 | 0.679790 | 0.574917 |
| 42 | 0010 | 718 | 972 | 183 | 4017 | 0.424852 | 0.796892 |
| 42 | 0011 | 561 | 284 | 340 | 4705 | 0.663905 | 0.622642 |
| 42 | 0100 | 645 | 400 | 256 | 4589 | 0.617225 | 0.715871 |
| 42 | 0101 | 519 | 244 | 382 | 4745 | 0.680210 | 0.576027 |
| 42 | 0110 | 728 | 937 | 173 | 4052 | 0.437237 | 0.807991 |
| 42 | 0111 | 561 | 285 | 340 | 4704 | 0.663121 | 0.622642 |
| 42 | 1000 | 672 | 498 | 229 | 4491 | 0.574359 | 0.745838 |
| 42 | 1001 | 549 | 274 | 352 | 4715 | 0.667072 | 0.609323 |
| 42 | 1010 | 737 | 1015 | 164 | 3974 | 0.420662 | 0.817980 |
| 42 | 1011 | 587 | 325 | 314 | 4664 | 0.643640 | 0.651498 |
| 42 | 1100 | 670 | 495 | 231 | 4494 | 0.575107 | 0.743618 |
| 42 | 1101 | 548 | 274 | 353 | 4715 | 0.666667 | 0.608213 |
| 42 | 1110 | 732 | 941 | 169 | 4048 | 0.437537 | 0.812431 |
| 42 | 1111 | 577 | 323 | 324 | 4666 | 0.641111 | 0.640400 |
| 43 | 0000 | 619 | 397 | 282 | 4592 | 0.609252 | 0.687014 |
| 43 | 0001 | 510 | 235 | 391 | 4754 | 0.684564 | 0.566038 |
| 43 | 0010 | 634 | 467 | 267 | 4522 | 0.575840 | 0.703663 |
| 43 | 0011 | 506 | 237 | 395 | 4752 | 0.681023 | 0.561598 |
| 43 | 0100 | 622 | 402 | 279 | 4587 | 0.607422 | 0.690344 |
| 43 | 0101 | 513 | 238 | 388 | 4751 | 0.683089 | 0.569367 |
| 43 | 0110 | 640 | 454 | 261 | 4535 | 0.585009 | 0.710322 |
| 43 | 0111 | 511 | 237 | 390 | 4752 | 0.683155 | 0.567148 |
| 43 | 1000 | 643 | 441 | 258 | 4548 | 0.593173 | 0.713651 |
| 43 | 1001 | 523 | 264 | 378 | 4725 | 0.664549 | 0.580466 |
| 43 | 1010 | 656 | 508 | 245 | 4481 | 0.563574 | 0.728080 |
| 43 | 1011 | 524 | 262 | 377 | 4727 | 0.666667 | 0.581576 |
| 43 | 1100 | 639 | 436 | 262 | 4553 | 0.594419 | 0.709212 |
| 43 | 1101 | 521 | 266 | 380 | 4723 | 0.662008 | 0.578246 |
| 43 | 1110 | 650 | 480 | 251 | 4509 | 0.575221 | 0.721421 |
| 43 | 1111 | 522 | 269 | 379 | 4720 | 0.659924 | 0.579356 |

The predeclared comparisons show the missing tradeoff:

- **Old adjustedP + new threshold (0001)** versus old endpoint0000: seed42 loses123TP and removes164FP; seed43 loses109TP and removes162FP.
- **New adjustedP + old threshold (1110)** versus new endpoint1111: seed42 adds155TP **and618FP**; seed43 adds128TP **and211FP**. Thus the73/87 retained lost-good cases from the prior selected-cohort report cannot be interpreted as a free recovery. Whole-cohort precision becomes.437537/.575221, versus new endpoint.641111/.659924.
- **New rawP + entire old calibration (1100)** versus old endpoint0000: seed42 adds29TP and87FP; seed43 adds20TP and39FP. This differs from1110 because it retains oldalpha/rule as well as oldthreshold.

Raw-quality decrease on the previously selected lost-good cohort does not imply a population-wide decline: with entire old calibration, new raw probabilities increase both true-good and false-good counts. These results describe changed operating points and interacting probability/calibration components. Binary thresholding andalpha-dependent defect consistency prevent unique additive causal attribution. No threshold is refit and no combination is promoted. Both seeds use the same cohort and are not independent confirmations.

Defect binary thresholds are not inputs to quality consistency; all10 raw defect probabilities are. The parent lost-cohort report remains unchanged. This additive report supplies the bad-class denominator and entire-cohort confusion tables requested for interpretation.

Primary results SHA256 `9a6403c1acaf44b7b7bddea66c283765426b431e54008860d41089287f22bff8`; source/config/table hashes recorded in completion_audit.json.
