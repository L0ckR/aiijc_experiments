# Independent CPU audit

This audit replays the saved predictions without training or GPU access. The first 500 rows are calibration and the remaining 1,021 rows are screen, matching the runner.

All arms contain the exact expected IDs in `manifest.calibration + manifest.screen` order, the exact `TARGET_COLUMNS`, and labels equal to `data/AIC_data/train.csv`. Applying each saved threshold vector reproduces:

- base: score **6.6944278896**, quality F1 **0.339888**;
- seed42: score **9.6449449566**, quality F1 **0.455796**;
- seed43: score **9.5641428905**, quality F1 **0.449612**.

Seed42 predicts no raw quality positives at the uncalibrated 0.5 cutoff because its screen quality maximum is 0.245085. Its screen quality AP is 0.399972 and ROC AUC is 0.807697, so useful ranking remains despite the absolute logit offset. The calibration threshold 0.112947 gives TP=116, FP=236, FN=41, TN=628.

Seed43 has 13 raw quality positives at 0.5. Its screen quality AP is 0.419828 and ROC AUC is 0.811070. The calibration threshold 0.156282 gives TP=116, FP=243, FN=41, TN=621. This also indicates a large absolute scale offset with moderate ranking, rather than an input, label-alignment, or metric bug.

The source constructs model inputs only from the image, fixed definitions, and eleven fixed questions. Gold labels are converted to digit IDs after input construction and are passed only to `single_token_ce`; evaluation uses the same fixed branches. No gold target is present in an input branch.

Probabilities have many exact ties. For quality, distinct values on calibration/screen are 8/8 for base, 21/22 for seed42, and 36/40 for seed43. The largest corresponding ties contain 161/339, 56/93, and 32/57 rows. `independent_audit.json` records distinct counts and largest ties for every label and split. The runner computes the LM-head matrix multiplication in BF16 and casts logits to float afterward. These measurements do not establish how an FP32 projection would affect rankings or scores; no separate FP32 inference was run.
