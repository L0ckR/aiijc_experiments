# OCR abstract-only ablation r01

Completed fixed ablation of the trained OCR residual: only the `abstract` probability is replaced; all other probabilities remain from the matched zero arm. Thresholds and quality rule are fitted on the 500 calibration rows per arm.

Score improves only **+0.017056** and **+0.016109** across seeds. `abstract` F1 rises .013259 in seed42 and falls .004550 in seed43. This does not justify a blend change.
