# Independent completion audit

Prepared before producer completion. Root must bind the terminal results, predictions, 18 checkpoints, six order archives, six initial states, and final audit source hash before registering execution.

The audit reuses the approved label-free parent loader for the 84-producer lineage. It independently reconstructs dev-only float32 scaling, arm masks, linear-softmax inference, 36 hard/soft raw tensors, 39 calibration thresholds and binaries, all per-outer and pooled metrics, canonical full predictions, and eight 2,000-draw outer-stratified intervals. It does not import the training runner or fit a router.

```bash
.venv/bin/python experiments/ensembles/reports/20260910_conditional_expert_router_r01/independent_audit/audit.py --config experiments/ensembles/reports/20260910_conditional_expert_router_r01/independent_audit/config.json
```
