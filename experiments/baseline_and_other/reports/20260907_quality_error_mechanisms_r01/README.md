# Quality error mechanisms audit

Two binary controls must be kept separate.

The audit's recomputed quality-only seven-source LR has 760/794 total errors for seeds 42/43. Its top-20%-disagreement region contains 500/527 of those errors. These counts support the error-strata analysis and the matched probability-only learned diagnostic.

The saved r02 predictions use calibration-selected quality reconciliation with predicted defects and therefore differ. Keys `same_label_7source_s42/s43` in `predictions.npz` have 783/780 total errors, of which 520/510 lie in the same 1,793-row disagreement gate. Correcting those gated errors with ground truth gives oracle quality-score ceilings **+1.657591/+1.648704**. These are the only counts associated with those oracle deltas. The gate is inference-available; the correction uses labels and is not a result.

A CPU learned diagnostic added predicted no-defect burden, maximum/mean defect burden, and disagreement to the quality logits. Against the recomputed quality-only control it gave **−0.0063/+0.0098**, with both bootstrap intervals crossing zero. Scalar probability consistency does not unlock the oracle ceiling.

Good rows exactly coincide with zero labelled defects. Most false-positive quality decisions occur among objects with one subtle defect, but true defect counts are oracle information and cannot define an inference gate.

## Cache constraint

No full 8,964-row raw patch cache exists. Available patch-derived caches cover only the 3,074-row development split, so a three-outer-fold patch-normality experiment would require new GPU extraction and is not ready to run. The existing full cache is `data/dinov2_b336/train.npy`, shape 8,964 × 6 × 1,536, containing per-view global DINO descriptors.

## Cheapest runnable experiment

Use the existing global descriptor cache to train a disagreement-gated residual quality classifier. For each existing outer split and seed:

1. Split outer-train 70/30 into fit/calibration exactly as r02.
2. Define the gate by the fit-only 80th percentile of standard deviation across seven quality probabilities; transfer the cutoff unchanged.
3. Build CPU features from the six cached DINO view descriptors: per-dimension mean, standard deviation, min and max across views, plus the seven quality logits. Fit a fixed `StandardScaler + LogisticRegression(C=0.1)` on fit rows. No PCA or hyperparameter search.
4. Keep saved r02 quality decisions outside the gate. On calibration, select one expert probability threshold for gated rows while retaining the baseline elsewhere. Apply it once to held rows.
5. Report `10 × ΔF1(quality)`, FP/FN transitions, gate coverage and paired bootstrap intervals for each seed.

This differs from the earlier global reference probe: it tests incremental correction of the strongest seven-source quality decisions, uses view-distribution statistics directly, and evaluates all three outer held partitions. It remains descriptive because source model-selection histories may overlap held labels. No gain is claimed before execution.
