# Independent audit

PASS for the eight saved arm/seed metrics. Reconstructed binaries from each saved probability matrix plus its saved calibration parameters reproduce every score and AP exactly. Per-label contributions sum to score within `1.78e-15`. Each NPZ contains the exact ordered 500 calibration and 1,021 screen IDs and labels from the fixed package. The saved normalizer equals the per-slot/per-channel mean and clipped standard deviation computed from the 1,553 training rows exactly; calibration/screen extremes cannot enter it. `zero` and `conditioned` initialization hashes are identical within each seed.

The reported conditioned-versus-zero total deltas are negative: **−.239624 / −.027339**. Standalone is also weak. This rejects the full conditioned head under the registered screen.

The positive `abstract` and `set` observations are not artifacts of comparison only to the newly initialized zero control. Against the actual historical selected strong SigLIP model on the same fixed screen lineage:

| Label | conditioned − selected contribution, seed42 / seed43 | conditioned − selected AP, seed42 / seed43 |
|---|---:|---:|
| abstract | +.044272 / +.035123 | +.040062 / +.056527 |
| set | +.009503 / +.008742 | +.003593 / +.000079 |

However, the complete conditioned score is lower than selected by **−.196770 / −.259754**, driven chiefly by quality contribution **−.187500 / −.346465**; quality AP is also −.020388 / −.038623. These label increments are post-run decomposition on a reused development screen. They justify preserving the diagnostic evidence, not a new blend or promotion decision.

Both Qwen3 candidates and the historical selected models use the same fixed 1,553/500/1,021 manifest lineage. Each model's alpha, consistency rule, and thresholds were selected only on the same 500 calibration rows and then applied to the same 1,021 screen rows. Qwen3 NPZs carry IDs and labels inline. Historical selected NPZs do not carry IDs; their alignment rests on the pinned manifest/package lineage and exact warm replay already verified by the paired-quality run, so this is a provenance-backed rather than inline-ID assertion.
