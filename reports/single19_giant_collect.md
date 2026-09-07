# Giant result collector prepared; no collection executed

`scripts/single19_giant_collect.py` is inert without explicit --collect or offline --audit. No network, GPU, remote command, watcher modification or model download occurred during preparation.

Explicit future collection (existing Colab CLI Python contains requests and colab_cli):

```bash
/home/lockr/.local/share/uv/tools/google-colab-cli/bin/python scripts/single19_giant_collect.py --collect --session SESSION_NAME --remote /content/single19_giant_compact_result --package reports/single19_giant_compact_package --output reports/single19_giant_collected
```

The output must be new. Keep the exact dispatched local package directory and its adjacent `.tar.gz` immutable until audit finishes; a newly rebuilt package intentionally fails identity checks against older dispatched results. The collection resolves only the existing session's fresh proxy in memory, reads bounded ContentsAPI files, never executes a kernel and never serializes credentials. All outward errors are classified by exception type rather than raw network text. Per-request limits come from fetch_small:4MiB encoded response/2MiB decoded content, connect5/read12seconds; overall POSIX deadline300seconds. A transport failure is collection failure, not evidence of VM death.

Prerequisites: remote status.json stagecomplete and artifacts_manifest.json complete. Manifest must bind package manifest, exact package archive and runner source SHA; it must enumerate6 required JSON files,4 prediction NPZs and4adapter files with positive sizes and SHA256. It is published by the finalized runner after artifacts and before statuscomplete. Missing manifest/status/files, changed manifest between initial/final reads or any SHA mismatch fails closed.

Downloaded: results, decision, paired CI, provenance,2smoke JSONs,4NPZs, final manifest/status. Adapter bodies are deliberately not downloaded; their remote Contents metadata sizes are checked and declared manifest hashes saved in adapters_metadata.json. Those **adapter SHA values are not independently verified** without downloading adapter bytes, and report flags explicitly say so. The exact14-file contract has no text log; status and per-run training/smoke audits serve as collected diagnostics and log_collection.json states that limitation. An external supervisor log is not guessed or fetched from an unrelated path.

Offline audit runs using the project's .venv, maximum2 CPU math threads, subprocess deadline120seconds. It independently verifies:

- Exact local package file SHAs,3074 distinct IDs and1553/500/1021 split/folds.
- Every prediction file has1521 IDs in exact calibration+screen order, identical reference labels, finite11 probabilities in[0,1].
- Refit decision rule/thresholds uses only500 calibration rows; agrees with saved values.
- Both actual2step smoke proofs, recorded peak<=11GiB and exact config provenance.
- Each seed/model screen score, quality AP and weighted defect AP; same-seed Giant−SO400M deltas.
- Fixed-seed200 paired row-bootstrap CI with fixed calibration thresholds; equality with remote results/decision/CI.
- Gate: meanΔ>=.15, both seed deltas>0, mean qualityAPΔ>=0. No ensemble, no screen tuning, no inferred LB score.

Audit-only command:

```bash
.venv/bin/python scripts/single19_giant_collect.py --audit --package reports/single19_giant_compact_package --output reports/single19_giant_collected
```

Four CPU tests: inert default; incomplete/traversal manifest rejection; missing-output rejection; successful real saved-prediction roundtrip with identical control/candidate followed by label-tamper rejection even after rehashing the tampered file. This fixture does not claim a real Giant result. Test log: single19_giant_collect_tests.log.
