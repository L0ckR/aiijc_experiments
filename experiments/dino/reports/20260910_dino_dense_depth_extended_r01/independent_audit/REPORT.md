# Independent extended-5890 completion audit

**PASS.** All eight saved arm/seed metrics, per-label AP/F1, and final binaries replay exactly from the frozen 5890-row predictions. The 5890 IDs are the exact complement of the manifest 3074 within the canonical 8964 labels.

Checkpoint metadata closes the defensive source-review gap for this execution: the four actual checkpoints contain the expected seed/depth and exactly the 1553 training IDs. All checkpoint and original calibration hashes match the executed configuration. The known16 replay values are evidence saved by the producer; this CPU audit did not rerun GPU inference.

Fixed score contrasts and conditional paired 95% bootstrap intervals:

- Seed 42 `all12`: -0.104826, CI [-0.284268, +0.084931].
- Seed 42 `all10_defects_only`: +0.061982, CI [+0.006032, +0.117732].
- Seed 42 `partial_scale_only`: -0.006798, CI [-0.024355, +0.011269].
- Seed 43 `all12`: -0.228020, CI [-0.433262, -0.001278].
- Seed 43 `all10_defects_only`: +0.059774, CI [-0.004279, +0.123313].
- Seed 43 `partial_scale_only`: -0.001922, CI [-0.014987, +0.010326].

The all-10-defect splice is positive for both seeds and keeps final quality bit-exact. The predeclared partial/scale splice does not transfer its screen benefit. Full all12 loses score because quality is changed. Intervals are descriptive and conditional on reused label history; no thresholds, subsets, or weights were selected here.
