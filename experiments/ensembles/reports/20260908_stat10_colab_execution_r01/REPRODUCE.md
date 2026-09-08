# Raw stat10 reproduction

This reproduces the measured `20260907_stat10_defects_only_r01` recipe. It does not train or tune anything on test data. The new geometry-v2 experiments are separate; changing the feature definitions underneath the old saved weights would invalidate this replay.

Local package: `/mnt/c/Users/doly2/ai_challenge_artifacts/stat10_colab_replay_r02/payload.tar` (2,089,246,720 bytes). SHA-256: `73182e2b95a994caf8c9d9cac7c11036d2222ec7543c5e9a0c0f8b8682296a58`. The payload includes the two full8964 image-model checkpoints, eleven CatBoost checkpoints, fixed preprocessing, source code, authoritative IDs, frozen recipes and hashed raw-file byte ranges. Reference files are used only for parity checks after computation.

## Standalone Colab steps

Use a T4 session with the versions in [requirements-replay.txt](requirements-replay.txt). This run uses Torch2.11/cu128 and torchvision0.26, with the other libraries matching the local reference. The local reference used Torch2.14; this difference is recorded and final binary parity must be measured.

1. Transfer `payload.tar` and verify its SHA-256 before extraction. Extract it to an empty working directory. The CLI transfer used `scripts/colab_audit_transfer.py` and the chunk hashes in `transfer_manifest.json`; no credentials are present in the package.
2. Install the pinned requirements in a fresh Python process, and verify all installed versions. The executed environment preparation is recorded by `scripts/prepare_colab_replay_environment.py` and `runtime_versions.json`.
3. From the extracted directory, run:

```bash
python scripts/reproduce_stat10_from_raw.py --config config.json
```

The runner downloads all669 pairs of original PNG/NPZ from the organizer archive and checks their hashes. It then computes the legacy base, topology and stat features; checks them against the saved reference; loads the saved full-refit weights; generates fresh probabilities; and applies the frozen separate quality/defect recipes. No cached reference probabilities are used to make predictions.

Outputs are `result/submission.csv`, `result/results.json`, three freshly computed probability CSVs, feature-parity diagnostics and stage status. `exact_binary_reproduction=true` requires all7,359 binary cells to equal the measured reference. A completed process with changed cells is recorded as numerical divergence, not as an exact reproduction or a new leaderboard score.

Execution status and final measurements are recorded in the experiment card. An external notebook URL is deliberately not synthesized; the actual runtime was reached through the official Colab CLI.
