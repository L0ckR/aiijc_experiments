# Deterministic first-update diagnostic: passed

Two fresh replicas for each of seeds42/43 used eight training objects and one optimizer update. `torch.use_deterministic_algorithms(True, warn_only=False)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` were set before CUDA context creation. Existing precision was retained. Both runs exited0.

Initial state, all four microbatch inputs/RNG/forward records, every gradient tensor hash and the complete post-update model hash matched exactly within each seed. Measured execution after startup:6.779718s and6.905203s. The four updates are a runtime diagnostic, not four trained models or a new score.

This confirms repeatability of the tested first updates in this environment. It does not prove entire multi-epoch trajectories or identify the original nondeterministic operation. Historical gradient norms are descriptive only. The duration r02 failure remains a failed paired experiment; no tolerance was widened again. Four fresh GPU fits are not automatically justified.

Primary results: [seed42](seed42/results.json), [seed43](seed43/results.json). See [configuration and protocol](experiment.json).
