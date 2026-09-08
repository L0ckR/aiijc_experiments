# Exact r03 remote dispatch

No remote execution occurred during this preparation. Root registers new launcher/bootstrap hashes before dispatch. Run these as standalone Python scripts (not notebook exec with inherited kernel arguments).

1. Upload `scripts/bootstrap_colab_stat10_r03.py` and run `python bootstrap_colab_stat10_r03.py`. It spawns dependency-only bootstrap under `/content/audit_stat10_replay_r01`; installation may overlap weight transfer. It never downloads raw images or meshes. If base Torch/torchvision differ, install pinned2.11.0/0.26.0 from official cu128 index; remaining versions match prior runtime pins. CUDA arithmetic smoke runs, no model inference.
2. Transfer original archive chunks and transfer_manifest.json into `/content/audit_replay_parts/`, or place original hash-correct `payload.tar` in `/content/audit_stat10_replay_r01/`. Transfer external recovery archive to `/content/audit_stat10_replay_r01/recovery_payload.tar`. Do not launch until transfer is complete.
3. Upload `scripts/launch_colab_stat10_recovery_r03.py` and run `python launch_colab_stat10_recovery_r03.py`. It verifies original archive/config and recovery archive/config/runner, extracts original first then recovery, waits for r03 bootstrap PASS, checks current package versions, and launches exactly `scripts/reproduce_stat10_from_raw_r03.py --config config_recovery_r03.json`.
4. Inspect `r03_bootstrap_status.json`, `runtime_gate_r03.json`, `execution_status_r03.json`, `inference_recovery_r03.log` and final `result_recovery_r03/results.json`. Final launcher completion requires exact_binary_reproduction true AND changed_cells0; process success alone is insufficient.

The stale r02 launcher provenance has been replaced in the prepared card. Existing r01/r02 scripts remain untouched. No old preparation worker should run: it downloads all raw NPZ again. Only r03 runner downloads669PNG (~245MiB); it uses checksum-proven r01 mesh features and explicitly records that two-runtime provenance.

Local check-only invocations passed for both workers. Local preflight verified actual external recovery archive checksum and its embedded config/source bytes, plus original transfer-manifest pins. Results: launcher_preflight.json. Replay source/config and external recovery archive are unchanged.

## CLI --file commands (argv-safe adapters)

Verified actual installed CLI syntax via `colab exec --help`: `exec --session NAME --file PATH --timeout SECONDS`. Use the self-contained adapters below, which embed the pinned launcher/bootstrap source and explicitly call `main([])`; inherited notebook/kernel sys.argv cannot become argparse flags. The standalone scripts still support normal Python argv and `--check-only`.

After root confirms a live assignment for the session name (currently no active GPU; commands below were NOT dispatched):

```bash
colab exec --session audit-replay-20260908 --file scripts/dispatch_colab_stat10_bootstrap_r03.py --timeout 30
```

After original payload and recovery archive transfers finish, the exact one-command launcher is:

```bash
colab exec --session audit-replay-20260908 --file scripts/dispatch_colab_stat10_launcher_r03.py --timeout 30
```

If root assigns a different authorized session name, change only `--session`. Do not pass the standalone launcher directly to notebook `exec --file`; use the adapter. Local `tests/test_colab_r03_launcher.py` passed3tests, extracting pure functions directly from the exact WORKER AST. Acceptance rejects false/nonzero/missing values, integer1 in place of true, and float0/boolFalse in place of integer0. The worker's subprocess uses the tested exactr03 command builder. No install or inference occurred during these tests.
