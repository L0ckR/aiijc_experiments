# Quality calibration stability r01

This exploratory CPU follow-up uses the exact current fold-0 raw block baseline and saved outer partitions. For each outer fold and primary seeds 42/43, the original 30% calibration block is the matched control. Two fixed consensus variants use three outer-train-only calibrators with seed offsets 0/1000/2000: median alpha and threshold with majority rule, or majority vote over their binary quality decisions. Held labels never select a calibrator or variant. All ten defect predictions are copied byte-for-byte from the matched baseline.

| Variant | Seed | Baseline | Candidate | Δscore | Quality FP/FN baseline → candidate | Paired 95% CI |
|---|---:|---:|---:|---:|---|---|
| Parameter median + majority rule | 42 | 13.901973 | 14.199486 | +0.297513 | 136/147 → 120/135 | [0.100898, 0.508145] |
| Parameter median + majority rule | 43 | 14.397465 | 14.175668 | −0.221797 | 192/81 → 166/113 | [−0.420372, −0.035824] |
| Binary majority vote | 42 | 13.901973 | 14.170865 | +0.268892 | 136/147 → 120/137 | [0.071741, 0.490527] |
| Binary majority vote | 43 | 14.397465 | 14.297061 | −0.100404 | 192/81 → 178/97 | [−0.237226, 0.052455] |

The parameter consensus reduces the between-seed candidate score range from `0.495492` to `0.023818`; its descriptive mean delta is `+0.037858`. Majority vote reduces the range to `0.126196`, with descriptive mean delta `+0.084244`. These means reuse the same rows and are not independent replications.

The stability hypothesis is partially supported: consensus pulls both primary-seed outcomes toward roughly the same score and reduces the FP/FN swing. It does not produce a reliable improvement. Both variants improve seed 42 and worsen seed 43; parameter consensus also has a negative outer split under seed 42, while all three seed-43 parameter splits are nonpositive. Decision: **NO-GO for promotion**. Treat this as evidence that the original high seed-43 quality score was calibration-sensitive, not as a new candidate or leaderboard estimate.
