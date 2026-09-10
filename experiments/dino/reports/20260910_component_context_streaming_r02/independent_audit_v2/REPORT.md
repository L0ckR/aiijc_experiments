# Independent completion audit v2

Versioned before any metric recomputation after r01 audit batching mismatch. This verifier uses the executed runner’s exact evaluation-index batch boundaries.

```bash
.venv/bin/python experiments/dino/reports/20260910_component_context_streaming_r02/independent_audit_v2/audit.py --config experiments/dino/reports/20260910_component_context_streaming_r02/independent_audit_v2/config.json
```

**Status: PASS.** The audit reconstructed all 1,521 calibration and screen probabilities exactly on CPU (`max_abs=0`), verified all four calibration binaries and reported metrics, checked the 1,553-row scaler lineage, checkpoint hashes, paired initial states, and all 40 paired epoch orders.

Candidate minus matched control:

- Seed 42: score +0.146289 = +0.060542 quality contribution and +0.085747 weighted-defect contribution. Conditional paired 95% CI [−0.304519, 0.585351]. Raw quality AP changed −0.024139; reconciled quality AP changed +0.002581.
- Seed 43: score +0.348559 = +0.247240 quality contribution and +0.101319 weighted-defect contribution. Conditional paired 95% CI [−0.083455, 0.789852]. Raw quality AP changed −0.002557; reconciled quality AP changed +0.005410.

Both point estimates are positive and both conditional intervals cross zero. This is reused-screen evidence for the joint component-context representation, not independent validation or a causal decomposition of component isolation versus reframing.
