# Correction to executed-result limitation

`results.json` has an inaccurate phrase in its first limitation saying that
calibration IDs differ. That phrase is superseded by the executed partition
checks in the same file and by [REPORT.md](REPORT.md): the historical and large
runs use the **same 500 calibration IDs**.

The comparison still changes train rows (1553 to 5461), recorded optimizer
updates (585 to 2049), and fit-only preprocessing. It remains a combined
training-regime contrast rather than a causal data-only estimate. Executed
`analysis.py` and `results.json` are intentionally preserved unchanged.
