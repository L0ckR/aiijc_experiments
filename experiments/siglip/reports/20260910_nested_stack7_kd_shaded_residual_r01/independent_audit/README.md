# Independent completion audit

Fail-closed CPU-only verifier for the 12 joint Stack7-KD shaded-residual fits. It reconstructs train-only geometry and epoch orders, validates original teacher/init/checkpoint lineage, replays every checkpoint at CPU4/B64, checks exact raw and binary artifacts including the historical zero control, independently refits calibration on each outer calibration split (actual sizes 1,985/1,974/1,994), and recomputes counts, F1, score, raw/reconciled AP and 2,000-draw outer-stratified paired intervals.

The draft config deliberately leaves producer results and all 12 checkpoint hashes unset. Bind those immutable terminal artifacts and register the audit before its one execution.

Command after registration:

```bash
PYTHONPATH=. .venv/bin/python experiments/siglip/reports/20260910_nested_stack7_kd_shaded_residual_r01/independent_audit/audit.py --config experiments/siglip/reports/20260910_nested_stack7_kd_shaded_residual_r01/independent_audit/config.json
```
