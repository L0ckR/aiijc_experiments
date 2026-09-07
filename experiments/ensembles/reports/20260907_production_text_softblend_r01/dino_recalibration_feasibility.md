# DINO recalibration feasibility

This is a read-only provenance audit. It does not load labels, compute a score, fit weights, or fit calibration.

`strong_full_oof_queue_r01/oof_dino.csv` is a complete, aligned 8,964-row OOF source. Its three slices reproduce their declared producers exactly: old DINO fold 0 (`3003` rows), reconstructed DINO fold 1 (`2965`), and reconstructed DINO fold 2 (`2996`). Matching full OOF sources also exist for SigLIP and geometry/statistics.

The phrase “new DINO” needs care. The fold-1/2 test CSV is a test-only arithmetic mean of two later checkpoints. It is not represented by a matching fold-0 OOF prediction, and both of those checkpoints trained on fold-0 rows. It therefore cannot be cross-calibrated on fold 0, and old stack meta-models or old calibration must not be applied to it.

The assembled DINO OOF is usable for a separately registered nested outer-fold blend study with SigLIP and stat OOF. It is not a clean identical-version DINO OOF: the old fold-0 config records the same nominal three-epoch last4 B1/accumulation8 recipe, but lacks a pinned historic source hash and explicit grad-scale field. Fold 1/2 document the later 40-epoch BCE head plus three-epoch last4 recipe with `grad_scale=65536`. Any result must state this heterogeneous provenance.

The valid repair is: for each outer fold, fit per-label blend/meta parameters and thresholds only on the other two outer folds, evaluate the held fold, and report all three folds plus pooled OOF as development evidence. After freezing a recipe, refit calibration on full OOF only for export. A true same-recipe full-refit DINO is preferred for test inference; using the existing fold-1/2 test mean requires an explicit train-distribution mismatch caveat.

The detailed machine-readable paths, hashes, and prohibited stale-calibration routes are in [dino_recalibration_feasibility.json](dino_recalibration_feasibility.json).
