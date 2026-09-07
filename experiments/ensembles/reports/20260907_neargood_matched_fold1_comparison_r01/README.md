# Matched fold1 near-good comparison

Completed fixed CPU evaluation on all 2,965 fold1 OOF rows. The fresh control and near-good candidate share seed42, warm head, one training epoch, horizon3, inputs and evaluation splits. Each method is independently calibrated on the complementary portion of the fixed three-way seed2026 cross-calibration; every row is held exactly once.

| Scope | Control | Near-good | Δ score | Δ quality | Δ defects | Conditional 500-bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Standalone | 14.251909 | 14.299178 | +.047268 | +.054579 | −.007311 | [−.040500, .136249] |
| Historical coupled blend | 14.348694 | 14.393826 | +.045131 | +.048652 | −.003520 | [−.062341, .167754] |
| Production-separate blend | 14.413141 | 14.405127 | −.008014 | −.004494 | −.003520 | [−.087598, .071180] |

The fold2 positive result does not replicate under the production-separate recipe on this matched fold1 comparison. Standalone and historical-coupled point estimates are mildly positive, but both intervals cross zero. The near-good weighting is therefore not promoted from this experiment.

Historical queue SigLIP scores 14.221909 standalone, 14.425480 coupled blend and 14.435075 production-separate blend. These are descriptive only because its selected epoch differs from the fresh one-epoch arms.

Independent audit replays all nine scores exactly, verifies contribution sums within `3.56e-15`, exact 2,965 unique fold1 IDs, disjoint calibration/held partitions with held coverage once, unchanged source hashes, and identical defect decisions between coupled and production recipes. No test inference or LB claim is made.
