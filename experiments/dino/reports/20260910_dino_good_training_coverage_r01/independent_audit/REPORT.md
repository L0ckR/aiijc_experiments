# Independent cohort audit

**PASS.** The query IDs are exactly the 5890-row complement of manifest train1553 plus excluded calibration500/screen1021 within the canonical 8964 labels. The training reference contains 234 true-quality rows; the extended query contains 901. Frozen prediction definitions replay to lost-both 30, lost-either 178, and retained-both 452.

Every saved equal-concat neighbor index is in `[0,1552]` and refers to the ordered train1553 reference array. Saved top-10 good fractions reproduce directly from the 234 training-good labels. For lost-both/lost-either/retained-both, their medians are 0.25/0.30/0.50, good-minus-bad cosine medians are -0.012512/-0.012704/+0.004193, and rows with zero good neighbors among the top ten are 2/12/5. This supports weaker visual coverage as an association, not a causal explanation or classifier proposal.

The reported raw-feature medians also replay: largest-component ratio 0.109/0.355/0.993 and boundary-edge ratio 0.650/0.323/0.333 for lost-both/lost-either/retained-both. These columns come from the historical sampled `train_features.csv` pipeline. They are not exact topology certificates, do not name a defect, and the small lost-both cohort plus wide IQR prevents a causal interpretation.
