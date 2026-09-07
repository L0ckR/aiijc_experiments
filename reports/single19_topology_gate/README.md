# Topology gate completed: reject this branch, no GPU promotion

All six CPU fits completed successfully in 223.01 seconds. The preregistered advancement criterion was not met: adjacency minus zero averaged **+0.019005177315203348**, below the required +0.15. Preserve `data/single19_topology_compact` as a verified reusable cache; no further topology training or GPU launch is authorized by this result.

| Seed | Zero local contribution | Mesh patches without edges | Mesh patches with adjacency |
|---|---:|---:|---:|
| 42 | 13.092141 | 13.011019 | 13.128438 |
| 43 | 13.530026 | 13.570320 | 13.531739 |

Exact mean paired score differences:

- Adjacency minus zero: **+0.019005177315203348**, conditional paired 95% CI [−0.072596, +0.137353].
- Noedges minus zero: **−0.020414393566237088**, CI [−0.095710, +0.060843].
- Adjacency minus noedges: **+0.039419570881440436**, CI [−0.023442, +0.129043]; individual seed differences have opposite signs.

Quality AP with adjacency rises only +0.001465/+0.001163 against zero. The positive score differences of +0.036298/+0.001713 are too small to justify advancement. No stable explicit message-passing benefit was demonstrated.

Protocol: one jointly trained image/geometry/mesh classifier; fixed original 1553 train / 500 calibration / 1021 screen IDs, metric BCE, batch 64, eight epochs, seeds 42/43, CPU two threads. Every cache row and its provenance passed independent audit before training. The zero arm has exactly zero local logits but inactive local parameters; noedges is the active-capacity comparator and retains BFS membership. All three arms share initialization and dropout RNG streams. The historical standalone head has a different dropout RNG stream because mesh-parameter initialization consumes random numbers, so its older scores are not exact replays of this zero control. The repeatedly reused development screen and historical feature selection are not pristine validation.

Saved artifacts: six PT checkpoints; six NPZ files containing calibration/screen probabilities, labels, IDs, calibrated thresholds and quality blend parameters; `results.json`, `paired_audit.json`, `paired_bootstrap.json`, `manifest.json`, `status.json`. Bootstrap uses 200 paired screen resamples with calibration held fixed; it does not include training or calibration-selection uncertainty. Prelaunch code/protocol hashes: `../single19_topology_gate_launch.json`. Terminal process exit was verified as zero; no fitting process remains.
