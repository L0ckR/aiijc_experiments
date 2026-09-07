# Future threshold optimizer maintenance

Implemented `src/calibration_thresholds.py::optimize_f1_thresholds` as a separate API for future experiments. Historical `src.metrics.optimize_thresholds`, saved calibration recipes, and the current submission were not modified or recomputed.

The new implementation:

- validates equal, non-empty two-dimensional shapes, binary labels, finite probabilities, and the `[0,1]` range;
- performs threshold arithmetic and output storage in float64;
- treats equal scores as indivisible groups under the actual `probability >= threshold` rule;
- retains the historical first-best/sparser cutoff tie policy;
- uses a midpoint between adjacent score groups when representable and the included score itself when adjacent float64 values have no interior representation;
- returns `nextafter(max_probability, +inf)` for an all-negative target, including when the observed maximum is exactly 1.

Regression coverage includes the `.9994/.9996` and below-`.001` clipping failures, an all-negative target containing probability 1, exact 0/1 scores, tied scores, adjacent float64 values, invalid contracts, and 200 deterministic random target samples checked against brute-force observed-score cutoffs.

Verification command:

```text
PYTHONPATH=. .venv/bin/python tests/test_calibration_thresholds.py -v
```

Result: five tests passed in 0.133 seconds on 2026-09-07T21:59:07.742633Z.

Source SHA256: `eb27e6d85bc0c47b016affe2a3713d1278bb9df919bba6a904a123fa6cb082ee`

Test SHA256: `4b1790c1836e635504b8bc9953e16c92393b8b49123db5bf202f4757dd52704d`

The independent audit of this blend found no observed impact from the legacy defect: zero of 418 saved thresholds hit `.001` or `.999`, and no relevant OOF/test probability was within half a float32 ULP of a selected threshold. This maintenance API prevents the bug in future calibration without changing the audited r02 outputs.
