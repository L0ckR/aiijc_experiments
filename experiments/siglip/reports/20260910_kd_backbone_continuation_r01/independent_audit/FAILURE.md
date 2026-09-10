# Audit launch sequencing failure

The first audit process (exec session37706) exited1 at the initial source/config/result assertion before CUDA setup, prediction replay or label access. The registration/hash-binding command (session97130) was still running when root launched that dependent audit; it later exited0. Root incorrectly treated the returned running session as completed preparation.

The startup-loaded spec bytes were not captured. The prior git draft had null result SHA and no checkpoint hashes; it is retained as config_before_binding_from_git.json. The now-bound config.json and original audit.log are retained too. This is an orchestration failure, not a model-training or numerical replay failure. No source or model checkpoint is changed.

Recovery uses the same immutable auditor and a fresh independent_audit_r02 directory with fully bound inputs, registered only after the preceding preparation was confirmed exit0.
