# Fixed VLM L2-logistic control

Score **12.595587**, quality F1 **0.642254**, support-weighted defect F1 **0.617305**; quality AP **0.672281** on reused screen1021.

Predeclared C=.01, max_iter=1000, no class weighting, no search. Uses all ordered4608 VLM features plus766 selected geometry coordinates, training-only mean/std, calibration500 thresholds and consistency rule. Eleven classifiers converged without warnings in1.54 seconds. It does not outperform the learned heads.

Predictions and trained coefficients are saved; no fold0 orLB evaluation.
