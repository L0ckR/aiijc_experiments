# Independent completion audit

Verdict: **PASS**. All four saved zero/shaded models reproduced all 1,521 calibration-and-screen probabilities and calibrated int8 binaries exactly on CPU. The verifier independently reconstructed every seeded initialization tensor, rebuilt all 40 epoch orders, checked train1553 preprocessing and checkpoint lineage, reconstructed normalized DINO+SigLIP and shaded-CLIP inputs, and matched calibration500 recipes, manual counts/F1/score, raw AP, and reconciled AP. Both zero arms also matched the historical raw predictions and binaries exactly.

The fixed shaded-minus-zero score differences were +0.501040 for seed 42 and +0.181528 for seed 43. Conditional paired 2,000-replicate intervals were [+0.175416, +0.846746] and [−0.112945, +0.479078], respectively.

The screen is reused development data. The result supports a fixed-arm diagnostic only and does not justify model selection or promotion.
