# Independent pre-execution metric review

Status: **PASS after the two lineage/documentation fixes**. No fit or GPU work was run by this review.

## Treatment mathematics

The treatment implementation is mathematically consistent with the original Stack7 KD objective. `weighted_kd_loss` first computes unreduced hard BCE with the original dev-only positive weights, multiplies only column 10 by a per-row quality coefficient, then takes the same elementwise mean. All ten defect hard-BCE columns retain coefficient one. The soft term remains the original unweighted Bernoulli cross-entropy over all 11 outputs at T=2 with multiplier `0.5 × T²`; the hard term retains multiplier 0.5.

For true-good rows where saved T2 teacher quality is below 0.5, the hard-quality coefficient is 2. Other true-good rows receive `(n_good - 2*n_hard)/(n_good - n_hard)`, which makes the sum of true-good hard-quality coefficients exactly `n_good`; non-good rows remain one. This conserves coefficient mass, not realized loss or gradient magnitude. The existing four CPU tests verify unit-weight reduction parity with the original KD loss, positive coefficient conservation, unchanged non-good weights, and finite gradients.

## Reproducibility and staging

The candidate uses the original saved initial state, 40 epoch order archives, dev-only geometry scaler, raw float16-to-float32 SigLIP cache, temperature-2 teacher tensor, AdamW settings, cosine schedule and seeded model construction. Resetting Torch and NumPy immediately before model construction reproduces the original dropout RNG starting state. Each of the six fits has the expected `40 × ceil(dev_rows/64)` updates and an exact CPU checkpoint replay.

All three label/teacher-derived maps are saved before the first fit. All six raw predictions and reloads are frozen before calibration labels. All six recipes and binaries are frozen before held labels. Reference Stack7 KD rows use exact per-outer `cal+held` IDs; the pooled union is checked against all 8,964 canonical IDs and comparisons retain both seeds.

## Resolved findings

1. The stale profile-permutation protocol text was replaced with the hard-good quality weighting contract.
2. The runner now reconciles every configured initial/order/geometry checkpoint with the exact audited original run record and its arm, identity, partitions and hashes. `metric_review/FINAL_INPUT_CHECK.json` records all six lineage checks and the three actual map counts (209, 204, 202) before fitting.

Final reviewed bytes: runner SHA-256 `02a1e78116e3ad2983aae8ec978ec3179bbbb62a999f53738fb975bc1fc34079`; config SHA-256 `0904946aa585283301c80145de8c83ceb021063816b150b7a3309dbd96a9c82b`.
