# Terminal-rearm collector prepared; not armed

Prerequisite selected explicitly: live PID481437/starttime20905838, source SHA057389890a82293c59e383804bf541ef4ea6a937c3e058a8fda959b93949b7a4 from its new provenance. Live command SHA747c8879426a95a49e4b8bf499ad6d113817b4aa077e4ccd1a7bf8d2f2f8a802. Preparation rechecked that the actual process runs the expected script with the exact terminal-rearm-audit argument. No watcher/collector/network/GPU was started.

New optional arguments --watch-prefix, --prefix and --output separate prerequisite status/provenance from collector claim/status/provenance/log and immutable results. All paths must be dedicated nonsymlink direct children of project reports, named single19_*. They must be distinct. Existing output, claim, status, provenance, partial status or collection log causes refusal, preserving older attempts. Defaults remain inert without --arm.

The collector now verifies the watcher source against its own provenance before arming, pins every predecessor source hash as well as collector/package sources, and checks drift throughout waiting. It captures exact PID/starttime/command; the terminal-rearm flag must match provenance. Dynamic prerequisite provenance/status paths are saved in the new collector provenance. Completion gating remains unchanged: no network until exact owner is terminal and its status is complete/exit0; any failure/reusedPID/status mismatch fails closed.

Future command, **not executed**:

```bash
.venv/bin/python -u scripts/single19_giant_collect_watch.py --arm --wait-pid 481437 --watch-prefix reports/single19_giant_colab_terminal_rearm --prefix reports/single19_giant_collect_terminal481437 --output reports/single19_giant_collected_terminal481437
```

Five tests pass, including negative path scope, collisions, wrongPID/sourceSHA/rearm-audit argument and executable, alongside prior completion gating tests. Exact live read-only binding passes. Preparation evidence: single19_giant_collect_terminal481437_preparation.json; tests: single19_giant_collect_terminal_rearm_tests.log. Independent reviewer metric_audit was requested to inspect this version without arming.
