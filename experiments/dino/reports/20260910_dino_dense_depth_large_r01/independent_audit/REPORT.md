# Independent metric audit: DINO dense depth large

Status: **PASS**. The frozen auditor completed once with exit code 0 after the producer had written terminal `raw_complete.json`, `calibration_complete.json`, and `results.json` artifacts and PID 1210858 was absent.

## Scope and protocol

- Primary comparison: one depth-12 model versus its matched depth-4 model on all 11 outputs. The official score is `10 * quality_f1 + 10 * support-weighted defect_f1` over the 10 defect labels.
- Secondary diagnostic: a fixed two-model splice that keeps the depth-4 quality prediction and substitutes the 10 depth-12 defect predictions. It is not a standalone-model gain.
- Split sizes were independently reconstructed as 5461 train, 500 calibration, and 3003 heldout rows for fold 0, with seeds 42 and 43. The same calibration and heldout IDs are reused between arms by design.
- The geometry preprocessing frame was independently refit on the 5461 training IDs and matched the saved columns, dropped columns, medians, means, standard deviations, kind, and training-ID hash exactly.
- `raw_complete.json` and `calibration_complete.json` both attest `held_labels_read: false`. The auditor's terminal gate ran before split reconstruction or any target extraction. All four raw prediction files existed before calibration, and all four saved recipes existed before heldout scoring.

## Independently reproduced heldout scores

| Seed | Arm | Quality F1 | Support-weighted defect F1 | Official score | GPU raw replay max abs | Calibrated binary replay |
|---:|---|---:|---:|---:|---:|---|
| 42 | depth 4 | 0.666666667 | 0.660081138 | 13.267478050 | 0.0 | exact |
| 42 | depth 12 | 0.679280984 | 0.670983059 | 13.502640427 | 0.0 | exact |
| 43 | depth 4 | 0.678068410 | 0.658754455 | 13.368228656 | 0.0 | exact |
| 43 | depth 12 | 0.663602941 | 0.664839679 | 13.284426201 | 0.0 | exact |

The auditor independently recomputed all 11 per-label confusion counts, label F1 values, raw AP values, calibration recipes, and official scores. They matched the producer artifacts at the asserted exact or numerical tolerances. Each of the four checkpoints recorded 2049 successful and 0 skipped optimizer updates; every intended trainable block had a finite positive first-update gradient norm and the sampled parameter changed.

## Contrasts and conditional uncertainty

| Seed | Full 11-output depth12 - depth4 | Conditional 95% bootstrap CI | Fixed 10-defect splice - depth4 | Conditional 95% bootstrap CI |
|---:|---:|---:|---:|---:|
| 42 | +0.235162377 | [-0.007746711, +0.475745962] | +0.109019204 | [+0.023226279, +0.199103998] |
| 43 | -0.083802455 | [-0.333934613, +0.151471022] | +0.060852238 | [-0.022225466, +0.138067342] |

The primary full-11 effect changes sign across seeds and both conditional intervals include zero. This audit therefore does not establish a reliable improvement from unfreezing all 12 blocks. The secondary fixed splice is positive in both point estimates, but it combines predictions from two separately fitted models; one of its two intervals includes zero, so it is evidence for a possible defect-side contribution rather than a standalone-model gain.

## Provenance, coverage, and limits

- Frozen auditor SHA-256: `685e9eaface6cb57ba8e18c1a122e656eed1f5c0d36f65239da5cb2fe03c3555`.
- Frozen audit config SHA-256: `6b8f89ad4c5865d85187264075b9e28858814825e01044b80d2f362b86647728`.
- Pinned producer config SHA-256: `f903edf8905b4d13b5a90857ea617bd7abbfb9a73e2ee2ad492b5d990310621d`.
- Pinned producer source SHA-256: `8b6813ed33811f1f6656dd78e25cb9f80edf7ff6ab1e6ea29339b69f0d11c2ce`.
- Independent result SHA-256: `57822f5a0d5d802da918e181160a480c30795f0b1ca813c2cb85fb235e2ab492`.
- Four of four checkpoints and all 3503 calibration-plus-held rows per checkpoint were replayed on CUDA. Producer reload and independent replay max absolute errors were 0.0 for every arm; all four calibrated binary tensors matched exactly.
- Input hashes, image hashes for train/calibration/heldout, checkpoint metadata and hashes, warm-head pairing within each seed, epoch orders, precision contract, trainable parameter set, pretrained hash, geometry schema, and recorded scores were covered by assertions. No failure, missing-coverage, non-finite probability, skipped-update, or replay-mismatch condition was observed.
- The bootstrap intervals use 2000 row-resampling replicates with fixed predictions. They are conditional uncertainty estimates and do not include training-seed, split-selection, calibration-selection, or repeated-experiment uncertainty.
- The same fold-0 calibration and heldout labels are used for both seeds and both depth arms, which makes paired contrasts appropriate but provides no independent-fold replication. The heldout set has been reused by the campaign, so these results should not be interpreted as a fresh external estimate.
