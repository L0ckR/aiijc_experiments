# SAM compact CPU gate prepared

One frozen SigLIP model with the established FrozenViewHead and full selected geometry. Control rho=0 and SAM rho=0.05 use identical architecture, source weights, per-seed initialization, batches, two-pass dropout masks and one-pass RNG continuation. Fixed 1553 train / 500 calibration / 1021 screen, seeds42/43, eight epochs, batch64, metric BCE, AdamW5e-4 and cosine horizon8. All data cleaning, positive/metric weights and scaling fit train only. Reused development screen, not a pristine holdout.

Seven tests pass. Real64fold2 gradient smoke with actual selected geometry and metric BCE passes in1.306s: rho0 reproduces ordinary AdamW parameters and RNG exactly across two updates. Two rho0.05 updates are finite. Second-pass exception or nonfinite loss restores exact original parameters and does not step the optimizer.

The4.48MB package pins all source and nine original data inputs, reuses existing image cache, and stores only prepared geometry/labels/splits. Run requires independent exact manifest review and a fresh output. Launcher defaults inert and caps its own CPU child at900seconds with two threads. Runtime repeats real smoke before all four fixed fits. Final13-artifact manifest contains sizes/SHA256 for five JSON, four prediction NPZ and four head checkpoints; written and verified before complete status. Calibration only selects thresholds/blend. Paired CI uses1000 bootstrap replicates and fixed calibrated predictions. Advance: mean score gain≥.15, both seeds positive, nonnegative qualityAP on each seed. No rescue sweep.

No full gate, GPU, cloud job or weight download started. This implements the explicit CPU stage in single19_sam_candidate_plan.md. It does not implement CUDA late-block SAM: that requires a separately reviewed accumulation-window/AMP/CUDA-RNG implementation and a shared GPU lease plus real memory gate. CPU SAM explicitly rejects CUDA parameters.

Protocol: reports/single19_sam_protocol.json. Tests: reports/single19_sam_package_tests.log. Real smoke: reports/single19_sam_real_smoke.json. Independent review requested before any full launch.
