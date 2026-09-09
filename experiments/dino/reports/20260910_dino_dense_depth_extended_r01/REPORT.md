# Dense DINO extended frozen evaluation — completed

Fixed all10-defect replacement preserves a small positive effect in both seeds. The preselected partial+scale replacement does not confirm. Fullall12 continues to lose overall score through quality. No new subset, thresholds or weights were selected.

| Seed | Arm | Score | Δscore vs last4 | Quality F1 | Weighted defect F1 |
|---:|---|---:|---:|---:|---:|
| 42 | last4 | 12.867911 | +0.000000 | 0.657436 | 0.629355 |
| 42 | all12 | 12.763084 | -0.104826 | 0.640755 | 0.635553 |
| 42 | all10_defects_only | 12.929892 | +0.061982 | 0.657436 | 0.635553 |
| 42 | partial_scale_only | 12.861112 | -0.006798 | 0.657436 | 0.628675 |
| 43 | last4 | 12.765194 | +0.000000 | 0.645801 | 0.630719 |
| 43 | all12 | 12.537174 | -0.228020 | 0.617021 | 0.636696 |
| 43 | all10_defects_only | 12.824968 | +0.059774 | 0.645801 | 0.636696 |
| 43 | partial_scale_only | 12.763272 | -0.001922 | 0.645801 | 0.630526 |

Descriptive full12-minus4 per-label differences (not permission for new posthoc expert selection):

| Label | ΔAP42 | ΔAP43 | ΔF1 42 | ΔF1 43 |
|---|---:|---:|---:|---:|
| OUTPUT:abstract | +0.007865 | +0.021588 | +0.040081 | +0.001269 |
| OUTPUT:artifacts | +0.001157 | +0.012230 | +0.029564 | -0.023904 |
| OUTPUT:intersection | -0.002458 | +0.003736 | +0.009442 | +0.023013 |
| OUTPUT:lowpoly | +0.022492 | +0.006819 | -0.006951 | +0.001083 |
| OUTPUT:noisy | -0.006310 | +0.002743 | -0.002138 | +0.015901 |
| OUTPUT:open | +0.011815 | -0.005078 | -0.005142 | -0.028251 |
| OUTPUT:partial | +0.024046 | -0.011193 | -0.000698 | -0.006028 |
| OUTPUT:scale | -0.020539 | +0.012898 | -0.056721 | +0.004536 |
| OUTPUT:set | -0.009272 | +0.007979 | -0.006692 | +0.036542 |
| OUTPUT:simple | +0.009325 | +0.001088 | +0.012598 | +0.001649 |
| OUTPUT:quality | -0.010664 | +0.012258 | -0.016681 | -0.028779 |

## Validity and limits

5890IDs exclude all3074 original1553train/500cal/1021screen. These labels have project history: extended held-for-these-models, NOT pristine independent validation. All4 frozen checkpoints retain exactly1553 training IDs, correctseed/depth and savedscalers. No refit or recalibration. Every model replays16knownscreen rows with rawmaxabs0 and exactbinaries at originalB2. All four fullprediction hashes were frozen before extendedlabels opened. Encoding/prediction stage 1230.997s (20.52min); no GPU work occurred in metric evaluation.

The all10 and partial+scale arms copy FINAL binary outputs and preserve baseline4 quality exactly; remaining labels are exact for partial+scale. They never recompute quality reconciliation from mixed probabilities. The comparison is against the matched DINO last4 control, NOT actual productionstack7. A +0.06 internal-control score difference is not an achieved leaderboard or production-blend gain. Two seeds share one dataset and are not independent validation cohorts. No confidence interval was predeclared/computed here.

Preserve all10-defect-only candidate and all saved probabilities/checkpoints for a separately fixed production comparison. Reject promotion of the full12 model and the preselected partial+scale candidate from this evaluation. Do not replace them with a newly cherry-picked label subset.

Primary results SHA `f8277ba3fa769235ec8545098387bdf6acad295cbcc903c3126b815f363baf16`. Predictions-complete SHA `6656839ebaacfe478499dc858070902ff24ba9745a778aa61c44e312e72a937f`. Source `173ac7cb14548e3d35785b8590a2a688b2c98312b34f27c50b5323ff6e6291c7`; config `49f28e2275b4b8fcfeb5ff5f8d9c85b79bfb8ea6e1279a0f55f8d53c9b4e9d76`. See completion_audit.json for checkpoint metadata, exactcalibration/binary replay and quality transition counts.
