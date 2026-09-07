# Data structure audit

Raw geometry/stat features were assembled identically for train and test, cleaned without labels, then used in a 3-fold OOF domain classifier (two CPU threads). Results report AUC, top median/missingness shifts, label cardinality, co-occurrence lift, and saved fold-0 quality F1 by defect cardinality. These are hypotheses for split-isolated experiments, not test-label evidence or a validation gain. The earlier probability-only result is retained as `results_probability_snapshot.json` because model probabilities confound model behaviour with domain shift.
