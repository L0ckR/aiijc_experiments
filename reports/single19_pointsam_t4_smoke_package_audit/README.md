# Point-SAM T4 package audit

**NO-GO to dispatch.** The package is inert and its declared checkpoint revision/SHA, T4 11 GiB, 300-second deadline, PointNeXt-v2 priority, source-config 1024×256 grouping, and decoder/cache/training prohibitions agree with the candidate record.

It is not yet an executable smoke package: there is no integrity manifest for package files, no bundled/pinned Point-SAM source tree or torkit3d/Apex build artifacts, and `run_smoke.py --execute` deliberately raises before checkpoint download, strict 484-key encoder load, raw-sample forward, SDPA/memory measurement, or finite/repeatability checks. There is also no machine-verifiable priority-proof or shared-lease acquisition implementation. Do not dispatch it.

A replacement must be independently audited before dispatch and fail closed on every missing pin, native equivalence mismatch, grouping override, lease/priority proof, timeout, memory cap, strict key mismatch, or non-finite/non-repeat output.
