# Near-good fixed blend — exploratory candidate

Export completed after central registration. The669-row CSV is preserved, **not promoted**; no leaderboard upload or result exists.

Raw probabilities use near-good SigLIP plus the saved old DINO/stat full-refit predictions: defects0.45/0.45/0.10, quality0.50/0.50/0.00. Quality reconciliation and thresholds are fitted only on all2996fold2rawOOF rows. This fits the inference recipe; no fitted calibration score is reported as validation. No model training, new weights or hyperparameter search occurred.

`submission_neargood_fixed_blend.csv` is byte-identical to `submission.csv`; SHA256 `23db05dcca103b2075b59274a2cdfbf30d8f14ac7498a275f3281df6618c16f5`. Primary provenance, thresholds and source hashes are in `results.json`.

Relative to the existing14.583071LB reference,164binary cells differ across131objects, including25quality decisions (`reference_comparison.json`). This is a separate exploratory full blend; it is not the text-prototype defect-only intervention with fixedquality.

Historical local matched delta+0.176904 had conditional95%CI[-0.0096,0.3916]. That is not reliable superiority evidence. Near-good epoch1 versus oldSigLIP epoch2, and DINO/statOOF-to-full-refit inference transfer, limit interpretation. The standalone near-goodLB result belongs to a different recipe and does not measure this candidate.
