# Corrected data structure audit

Raw-feature train/test domain classifier uses 3-fold OOF, median imputation inside each fold, and two CPU threads. Label cardinality is aligned by saved `item_id` to train labels; quality is asserted equivalent to zero defects. For zero-defect rows we report quality recall; for positive-cardinality rows quality false-positive rate, never F1 against an all-negative truth stratum. Co-occurrence lift is P(A,B)/(P(A)P(B)) using int64 counts. Results are descriptive hypotheses without test labels.
