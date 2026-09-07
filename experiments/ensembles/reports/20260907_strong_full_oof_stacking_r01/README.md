# Full strong OOF stacking

SigLIP2 SO400M, DINOv2 base and stat probabilities cover the same8964 train IDs. This run fits198 binary meta-classifiers: three fixed methods, two seeds, three outer partitions and eleven targets. Same-label logistic sees three logits for one target; cross-label logistic/CatBoost see all source logits and per-label mean/std/min/max probabilities.

The matched baseline blends defect probabilities .45SigLIP+.45DINO+.10stat. Its quality prediction comes from a separately calibrated .5SigLIP+.5DINO source, including that old source's own defect context. Fitting, calibration and evaluation rows of the meta-model are disjoint. No method/target cherry-picking is allowed from held outcomes. Paired bootstrap intervals are conditional on saved predictions and calibration.

This is a development comparison, not nested validation: base models trained with original folds have overlapping training labels relative to new meta outer partitions; their checkpoints were also chosen using original held labels. No independent leaderboard improvement is claimed from this screen.

Primary files: config.json, command.txt, results.json when completed, predictions.npz, raw_probabilities.npz and splits.npz. Source hashes, parameter choices and all cal recipes are retained. Each meta-model is saved in the associated ensemble models directory.
