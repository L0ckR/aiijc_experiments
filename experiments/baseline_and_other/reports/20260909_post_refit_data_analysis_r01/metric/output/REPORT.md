# Stack7 post-refit error budget

The frozen nested score is **14.252818**: quality contributes **7.215850** and support-weighted defects **7.036968**. Relative to matched baseline3, the gain is +0.310202 from quality and +0.271208 from defects.

Quality remains the largest scored loss: F1 0.721585 with 1,038 TP, 467 FP, and 334 FN. The labels are internally exact in this dataset: all 1,372 zero-defect rows are quality-positive and every row with one or more defects is quality-negative. Consequently, all 334 quality FN are zero-defect objects and all 467 quality FP have defects. Of the FP, 363 are singleton-defect rows. The largest overlapping true-defect groups among quality FP are lowpoly (154), noisy (142), and simple (124); counts overlap for multi-defect rows.

The calibration-only quality ablation selected product reconciliation with outer-specific alpha 0.45/0.65/0.80 and reproduced the saved stack7 binaries and score exactly. Direct/max alternatives therefore expose no unused calibration gain under this fixed protocol.

Highest actionable score budgets are:

1. **Quality consistency on singleton defects versus zero-defect objects.** It contains 363 of 467 quality FP plus all 334 FN. A measurable next test should train a quality/any-defect consistency model inside each training fold and require improvement over the existing product reconciliation on outer-held rows.
2. **Simple and lowpoly defect heads.** Their nondeployable perfect-label upper bounds are 0.537 and 0.404 score, respectively, and their current FN counts are 404 and 350. A candidate must improve these held F1 contributions while freezing quality and all other labels.
3. **Intersection is weak but low-support.** F1 is 0.115 with 79 FN and 350 FP, yet its weighted score contribution is only 0.013. It is a precision problem worth isolating after the higher-budget quality/simple/lowpoly work, not the first large-gain target.

The per-label perfect-correction budgets are diagnostic upper bounds. With label supports and every other binary column fixed, they are additive: their sum is 5.7471818993, exactly `20 − 14.2528181007`. They are not expected deployable improvements. Repairs aimed at overlapping quality-error strata can change the same rows and reconciliation jointly, so those mechanism-level gains need not be additive. All findings reuse development objects and fixed outer history; they do not estimate leaderboard improvement. The proposed raw87 quality-head family has already failed in all three CPU arms here and in earlier related screens; repeating it is not recommended.
