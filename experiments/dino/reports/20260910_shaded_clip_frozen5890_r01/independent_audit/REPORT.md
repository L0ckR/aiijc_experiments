# Independent completion audit

Verdict: **PASS**. All four frozen checkpoints reproduced the first 64 calibration controls and all 5,890 target probabilities and saved-recipe int8 binaries exactly on CPU. Source training, checkpoint, initialization/order, scaler, cache, recipe, and staging provenance passed. Manual target counts, F1, score, raw AP, reconciled AP, and producer deltas also matched.

The fixed shaded-minus-zero score deltas were +0.251957 for seed 42 and −0.000769 for seed 43. Conditional paired 2,000-replicate 95% intervals were [+0.107811, +0.394577] and [−0.125445, +0.120033], respectively.

Both seeds are retained. The 5,890 rows are reused development data, so this is fixed-arm evidence without selection or promotion.
