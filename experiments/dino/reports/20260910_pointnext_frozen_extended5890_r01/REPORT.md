# PointNeXt fixed transfer on5890 objects

Completed frozen inference and independent six-model CPU replay. No training or calibration was performed.

| Seed | Zero | Mean | Local | Local−zero | Mean−zero |
|---:|---:|---:|---:|---:|---:|
|42|13.014295444|12.726757099|12.963685936|-0.050609508|-0.287538345|
|43|13.196696292|12.923015845|12.931937909|-0.264758383|-0.273680447|

Both PointNeXt branches lose to the matched zero on both seeds. Local−mean is +.236929/+.008922, but mean itself loses to zero, so this is not a source improvement. Local−zero conditional95%CI are [-.245323,+.142603]/[-.474838,-.074845]; mean−zero intervals are negativeboth. All2000-replicate paired intervals are in independent_audit/results.json.

The raw quality AP also declines for local versus zero on both seeds. Product reconciliation additionally reduces its AP; losses cannot be explained only by transported thresholds. Defect-only contribution is mixed (+.075718/−.080785). Good prevalence is similar between screen1021 (157/1021) and extension5890 (901/5890).

Keep the early positive1021 result and all artifacts, but do not escalate/refit this exact recipe or tune rescue thresholds on5890. These objects were held for the fitted heads but have prior development history; they are not pristine validation.

Independent audit replayed known64 calibration plus all5890 probabilities for all6 checkpoints exactly under originalCPU4/B64; original recipes/binaries and independent NumPy officialscore/F1/AP/confusions matched. Saved normalization helper was reused, without refitting; this is not an independent normalizer implementation. See [critic review](adversarial_review/POSTFIT_REVIEW.md).
