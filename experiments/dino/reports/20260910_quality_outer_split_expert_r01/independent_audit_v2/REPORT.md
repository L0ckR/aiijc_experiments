# Independent completion audit

**Status: PASS.** All six dev/cal/held ID contracts and dev-only scalers matched their checkpoints. Independent batch-64 CPU reconstruction agreed with saved probabilities within one float32 ULP (`max_abs=7.45e-9`); every v2 threshold, binary, and reported metric was exact. The three held partitions cover all 8,964 rows exactly once, canonical labels and baseline 14.252818 replay exactly, and all ten stack7 defect columns remain unchanged.

- Seed 42: score 13.913035, delta −0.339783, conditional 95% CI [−0.493952, −0.179814], quality AP 0.735093.
- Seed 43: score 13.885164, delta −0.367654, CI [−0.531739, −0.206315], quality AP 0.741068.

The apples-aligned outer-split uniform expert is negative for both seeds. This closes the training-set mismatch concern for this fixed architecture but remains reused outer-fold development evidence rather than pristine validation.
