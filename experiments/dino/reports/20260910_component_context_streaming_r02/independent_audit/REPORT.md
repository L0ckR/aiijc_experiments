# Independent completion audit

Prepared before the full head outputs existed. Run only after the terminal 3,074-row encoder completion marker and all four full head artifacts are present:

```bash
.venv/bin/python experiments/dino/reports/20260910_component_context_streaming_r02/independent_audit/audit.py --config experiments/dino/reports/20260910_component_context_streaming_r02/independent_audit/config.json
```

The audit reconstructs all 1,521 calibration and screen probabilities on CPU, checks the frozen model and preprocessing lineage, verifies exact calibration binaries and reported AP/F1/score, checks paired initial states and epoch orders, and computes a fixed 2,000-replicate conditional paired bootstrap. Results remain pending until the full run completes.
