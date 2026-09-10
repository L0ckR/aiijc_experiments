# Independent whole-cohort audit

**Status: PASS.** The independent float64 replay matched all 32 saved confusion records: 16 fixed factor combinations for each of seeds 42 and 43. The primary `results.json` SHA-256 is `9a6403c1acaf44b7b7bddea66c283765426b431e54008860d41089287f22bff8`; every configured input hash also matched. The 5,890 aligned rows contain exactly 901 true-quality positives and 4,989 negatives. Direct application of each saved depth-specific recipe reproduced all four saved endpoint quality binaries exactly.

Bits are ordered `(raw quality, raw defects10, alpha/rule, quality threshold)`, with `0=depth4` and `1=depth12`. Thus:

- `0001` versus `0000` changes only the quality threshold. It loses 123 TP while removing 164 FP for seed 42, and loses 109 TP while removing 162 FP for seed 43.
- `1110` versus `1111` changes only the quality threshold. It gains 155 TP together with 618 FP for seed 42, and gains 128 TP together with 211 FP for seed 43. This is not a free recovery.
- `1100` versus `0000` holds the depth4 alpha/rule and threshold while substituting depth12 raw quality and defect probabilities. It gains 29 TP with 87 FP for seed 42, and 20 TP with 39 FP for seed 43.

These are algebraic substitutions on the reused 5,890 labeled cohort. They involve no fitting, calibration selection, candidate score, or causal estimate.
