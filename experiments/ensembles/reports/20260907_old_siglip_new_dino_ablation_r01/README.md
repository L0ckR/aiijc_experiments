# Old SigLIP + new DINO ablation

This run changes one input in the selected stat10 submission recipe: old full-refit DINO probabilities are replaced by the arithmetic mean of the new fold1 and fold2 DINO test probabilities. Old full-refit SigLIP, stat probabilities, weights, quality rule, alpha values, and all thresholds remain fixed.

The control rebuild is byte-identical to `20260907_stat10_defects_only_r01/submission.csv` (SHA-256 `6f58e5c92515d34205ae47b29b0d06db74fcc832be4e8aea643e46a462498720`). The candidate changes 102 label cells on 86/669 objects; 18 changes are in quality. No labels, model fitting, calibration selection, or GPU work occur in this assembler.

There is no valid local score for the replacement. The fold1 and fold2 DINO models trained on 5999 and 5968 rows respectively, and both include original fold0 rows. Scoring their mean on fold0 would therefore be invalid. Treat the candidate as a test-only counterfactual artifact and keep it separate from the fixed-metamodel stacking replay.

The earlier failed strong-stack test run used exactly the same old SigLIP, old DINO, and stat test files as the selected blend. Its leaderboard decline came after the stacking transformation and cannot by itself support the claim that the old SigLIP source degraded.

User LB 2026-09-07 03:37 MSK: 14.581879364343585; delta versus oldbest -0.001191816. No aggregate improvement; oldbest retained. See leaderboard_result.json.
