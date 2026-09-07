# New standalone candidate: SAM-trained SigLIP, CPU feasibility only

Repository rg found no sharpness-aware minimization/SAM-optimizer/ASAM experiment. Existing SAM-B is a segmentation encoder, not this optimizer. Mixup, EMA, asymmetric loss, label smoothing and R-Drop were found and are not proposed again. This candidate changes the training objective around a model's weights while preserving one encoder/head and one prediction; it is neither an ensemble nor another feature/threshold modifier.

Evidence motivating the hypothesis: single19_representation_ceiling_audit.md records frozen-head train loss approximately.27→.004 while validation declines. SAM penalizes locally sharp weight-space minima and has published classification/fine-tuning generalization results; whether that helps these normal-map labels is unmeasured. [Primary SAM paper](https://arxiv.org/abs/2010.01412). This provides a causal reason for a bounded test, not evidence of a guaranteed14.4 improvement or a measured route to19.

## Completed CPU feasibility

64 actual fold2 training IDs and their cached SigLIP6×2304 descriptors/labels; no calibration/screen rows. Explicit dummy6-column zero geometry, ordinary BCE and two8-step runs: these test the optimizer implementation only, not a candidate model score. No full gate, weights download, GPU/Colab or watcher edits.

| Radius | Steps | Wall seconds | First loss start/end | Perturbed loss start/end | Parameters finite |
|---|---:|---:|---|---|---|
| rho0 matched two-pass |8|.302248|.727607 / .287923|.727607 / .287923|yes|
| rho.05 |8|.252157|.727607 / .300771|.869191 / .340979|yes|

Both paths perform two forward/backward passes. Tiny warm timings do not show a SAM speed advantage; expect approximately twice ordinary forward/backward computation. Candidate's perturbed loss is higher on all8steps, consistent with the intended local adversarial direction. Training loss differences are not validation evidence.

Two tests PASS: rho0 reproduces ordinary AdamW weights and dropout RNG state **exactly**; injected second-pass exception restores original parameters and does not update optimizer state. The implementation snapshots original parameters and uses copy_ restoration to avoid add/subtract rounding drift. It reuses the first-pass CPU dropout mask on the second pass and restores the RNG continuation to one-pass consumption. Any exception/nonfinite gradient/loss aborts before optimizer step. FrozenViewHead has no BatchNorm running-stat update complication.

Files: scripts/single19_sam_feasibility.py, tests/test_single19_sam_feasibility.py, single19_sam_feasibility.json/log/tests.log. The primitive is deliberately CPU-only; do not insert it unchanged into a CUDA trainer.

## Predeclared bounded next gate, NOT launched

- Exact1553train/500cal/1021screen, seeds42/43, frozen SigLIP cache, original full selected geometry with train-only cleaning/scaling and metricBCE weights. Use the established FrozenViewHead architecture, AdamW lr5e-4/weight_decay.01,8epochs/batch64, clipping5, fixed cosine horizon8.
- Two same-parameter/same-initial-state arms: two-pass rho0 versus rho.05. Same batches and within-step dropout mask/RNG continuation. No rho/epoch grid, no changed dropout, no EMA or mixed predictions. rho0 must reproduce historical ordinary-AdamW control numerically before interpreting treatment.
- Calibrate only on500rows; evaluate screen once at fixed final epoch; save IDs/probabilities/thresholds. Require mean scoreΔ>=.15,2/2positive, nonnegative qualityAP change on each seed and pairedCI reported. Fail closes this fixed recipe; no rescue sweep.
- Budget2CPU threads,4heads, hard15minute bound. Existing comparable four-head gate took36.64seconds; two-pass compute suggests order1–3minutes, unmeasured. No new feature cache; perturbation storage adds one head parameter copy, not a second deployed predictor.

Only a positive compact result would justify a separately authorized matched full-fold assessment. To target the current~14.4 image-trained model, eventual SAM over late-block+head weights would need a dedicated CUDA implementation: same accumulation-window objective on both passes, explicit AMP unscale handling, CUDA RNG restoration, no double optimizer step and measured additional memory/runtime. Do not silently call the CPU primitive on CUDA or treat microbatch SAM as equivalent to full accumulation SAM. Keep source/fold/epoch horizon identical to its control, then independent fold replication. None of this GPU work is started or queued here.

## Judgment

SAM is genuinely distinct from the closed branches and cheap enough for one controlled CPU test. The present result establishes numerical feasibility only. Its credible expected scope is a modest generalization improvement; no completed experiment supports a leap from14.4 to19. Representation limitations and label difficulty may dominate regardless of optimizer. Stop after the fixed gate if measured evidence is absent.
