# Error and headroom audit

This CPU-only audit uses the exact 3003 fold-0 IDs, labels, predictions and outer splits from `20260907_current_full_stacking_fold0_r01`. All source hashes and ID order are stored in `results.json`. Per-label score contributions add exactly to the challenge score for both baseline seeds.

## Where score is lost

Quality dominates the deficit: `3.1340` score points for seed 42 and `2.6634` for seed 43. Its calibration is unstable in direction: seed 42 has 136 FP / 147 FN, while seed 43 has 192 FP / 81 FN. The source-only error probe reports ROC AUC `0.882/0.876` and AP `0.344/0.330`, but this is only a diagnostic crossfit ranking: saved baseline error labels on an outer-train row can come from another calibration fold whose calibrator used the current outer-held labels. It is not fully isolated predictor evidence and cannot support promotion. The measured quality changes from existing stacking are inconsistent.

The largest mean defect deficits are simple `0.5046`, lowpoly `0.4139`, noisy `0.4027`, open `0.3767`, artifacts `0.3095`, and set `0.3115`. Error visibility is substantial for simple/lowpoly (outer-held ROC AUC `0.851/0.856`). A calibrated stat decision is correct on 87–95 baseline-simple errors and 83 baseline-lowpoly errors per seed, but it also introduces 128–144 and 126–155 unique errors respectively. This is gating headroom, not evidence that unconditional replacement helps.

Among already measured stacks, cross-label logistic improves artifacts F1 in both seeds (`+0.033989/+0.018999`) while losing overall score. Same-label logistic improves open F1 in both seeds (`+0.018200/+0.009783`) while its total score is mixed. These are post-hoc label findings and require new confirmation.

## Oracle versus available signal

A per-cell oracle that reads the true label and chooses any correct decision among baseline, SigLIP, DINO and stat reaches `16.861981` and `16.994138`, headroom `+2.960008/+2.596673`. This is unattainable and, under the tested calibrated decisions, still below 19. It must not be reported as a candidate score. The actual all-target methods were far smaller and unstable: same-label logistic `+0.091942/−0.034692`, cross-label logistic `−0.055317/−0.250131`, and CatBoost `+0.077622/−0.119467`.

## Three testable hypotheses

1. **Stable quality calibration.** Fit no new predictor initially. Within each outer-train block, select a consensus alpha/rule/threshold by a fixed worst-split or median objective across multiple inner calibration partitions, then score once on outer-held rows. The hypothesis is that reducing the observed FP/FN swing improves both seeds. Include the current calibration as an explicit zero-change fallback; do not use hard logical forcing, which already failed.

2. **Sparse artifacts/open correction.** Test only an artifacts cross-label logistic head and an open same-label logistic head, freezing the other nine labels plus quality. Fit on meta-fit, select enable/disable and threshold on calibration, and evaluate on held rows. Because these labels were selected from this audit, confirmation must use a fresh fold or a newly nested selection layer; the fold-0 deltas above are motivation, not confirmation.

3. **Simple/lowpoly baseline-versus-stat gate.** Train a two-action gate per label that chooses the baseline or stat decision from source probabilities and disagreement features. The gate must have a zero-change fallback, fit only on meta-fit, tune only on calibration, and score on held. The hypothesis is that it can retain some of the 83–95 uniquely correct stat decisions without accepting the larger 126–155 unique-error cost. A new geometry/detail expert is warranted only if this bounded gate fails, because simple/lowpoly carry about `0.9185` combined score deficit while current probability-only stacks did not improve them consistently.

All findings reuse development fold 0 and previously selected base models. No leaderboard estimate or promotion decision follows from this audit.
