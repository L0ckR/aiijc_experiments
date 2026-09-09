# Stack7 full-refit meta protocol

The source order is exactly `SOURCES` from the completed nested experiment. `base7_oof.npz` contains each original outer fold's held predictions from the corresponding seven dev producers. Its provenance file pins every job, fit report, and prediction hash.

For deployment calibration, three same-label LR models train on two original folds and predict the third. One `block_calibration_v2` recipe is fit to the resulting 8,964 cross-fitted meta predictions. A final same-label LR is then fit to all 8,964 base OOF rows. This calibration is a deployment recipe and is not reported as a new validation score. The completed nested score remains the evidence for the branch.

Test inference is separate and requires seven full-refit test probability matrices in the same immutable source order. It saves raw source probabilities, raw meta probabilities, binaries, and a new submission without overwriting any prior submission.
