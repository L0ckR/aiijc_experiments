# Independent pre-fit audit

**PASS** for runner SHA-256 `6d806d073ea3c8864658d6a63ece0f43431f8c679a68778d385f6aadb4ca3955` and config SHA-256 `506f77852049616ea813ebfc438a377e0e8bb2dad509b81ac195dbbf5c8b4d6e`.

The four-fit contract is fixed to depths 4/12 and seeds 42/43. Each seed uses one train-1553-only 40-epoch warm head for both arms. Image inputs are six RGB views through the pinned DINO-B transform and external checkpoint; geometry cleaning and scaling use only train1553 and produce 766 columns. Both arms use three fixed epochs, B2 with sample-weighted accumulation 4, 585 required successful optimizer updates, GradScaler initial scale 1024, the same training order/RNG initialization, no augmentation/TTA, and final-epoch evaluation only.

The first successful optimizer window requires present, finite gradients in every trainable block and a finite positive aggregate norm for each. It then verifies a finite nonzero update of a deterministic parameter from the earliest trainable block (block 8 for depth4; block 0 for depth12). These diagnostics are saved in the checkpoint and result. The final revision additionally checks the aggregate norm itself with `math.isfinite`, closing the possible overflow gap.

Raw predictions for all 1,521 calibration+screen rows must replay within `1e-6` from the saved trainable state over pinned external weights, with calibrated binaries exact. Calibration uses only cal500 through block-calibration v2; held1021 labels are loaded only after fixed training and serialized raw replay. No held-driven epoch or arm selection occurs. Two targeted CPU accumulation tests and compilation passed before launch.
