# Independent completion audit

Prepared before producer completion. Root must bind the terminal producer result, six checkpoint hashes, two initial-state hashes, two order archives, and the final audit source/config hashes before registration and the sole execution.

The audit performs two independent full parent-head CPU replays, six residual-only checkpoint replays, exact parent-batched probability reconstruction, calibration/binary replay, manual held metrics/AP, and four paired 2,000-draw intervals. It does not fit a model.

```bash
.venv/bin/python experiments/siglip/reports/20260910_layered_depth_kd_screen_r01/independent_audit/audit.py --config experiments/siglip/reports/20260910_layered_depth_kd_screen_r01/independent_audit/config.json
```
