# Within-training TTA diagnostics

Read-only differences of the18 already saved cal500/screen1021 results; no refitting, threshold changes, or new model selection. Each TTA has its own calibration. This measures the complete TTA+calibration policy, not a threshold-fixed intervention. Seeds share the same reused development split.

| Training | Seed | TTA contrast | Score Δ | Quality contribution Δ | Defect contribution Δ |
|---|---:|---|---:|---:|---:|
| none | 42 | legacy minus none | +0.139229 | +0.143590 | -0.004361 |
| none | 42 | foreground minus none | +0.221682 | +0.164230 | +0.057453 |
| none | 42 | foreground minus legacy | +0.082453 | +0.020640 | +0.061814 |
| none | 43 | legacy minus none | -0.085730 | -0.089094 | +0.003364 |
| none | 43 | foreground minus none | -0.064142 | +0.169772 | -0.233915 |
| none | 43 | foreground minus legacy | +0.021588 | +0.258866 | -0.237278 |
| legacy | 42 | legacy minus none | +0.151713 | -0.003112 | +0.154825 |
| legacy | 42 | foreground minus none | -0.326428 | -0.370082 | +0.043654 |
| legacy | 42 | foreground minus legacy | -0.478141 | -0.366970 | -0.111171 |
| legacy | 43 | legacy minus none | +0.160448 | +0.115497 | +0.044951 |
| legacy | 43 | foreground minus none | +0.127213 | +0.055559 | +0.071654 |
| legacy | 43 | foreground minus legacy | -0.033235 | -0.059938 | +0.026703 |
| foreground | 42 | legacy minus none | -0.062832 | -0.233353 | +0.170520 |
| foreground | 42 | foreground minus none | +0.011690 | -0.093218 | +0.104908 |
| foreground | 42 | foreground minus legacy | +0.074523 | +0.140135 | -0.065612 |
| foreground | 43 | legacy minus none | +0.028118 | +0.125176 | -0.097058 |
| foreground | 43 | foreground minus none | +0.097342 | +0.129393 | -0.032051 |
| foreground | 43 | foreground minus legacy | +0.069224 | +0.004217 | +0.065007 |

## Foreground TTA versus legacy TTA: label-level evidence

Both-seed signs below are descriptive replication across optimization seeds, not independent heldout confirmation. Zero deltas count as ties. Full per-label deltas for all18 within-training contrasts are in TTA_DIAGNOSTICS.json.

| Fixed training | F1 positive both seeds | F1 negative both seeds | AP positive both seeds | AP negative both seeds |
|---|---|---|---|---|
| none | scale, set, quality | intersection, open, simple | lowpoly, noisy, set | abstract, simple |
| legacy | — | intersection, lowpoly, set, quality | set, quality | abstract, artifacts, intersection, lowpoly, open, partial, scale |
| foreground | abstract, set, quality | lowpoly, noisy, partial | abstract, intersection, partial, set, simple | artifacts |

## Default-policy implication

Do not silently change TTA for an existing legacy-trained checkpoint or reuse its calibration: for legacy training, foreground-minus-legacy TTA score is negative for both seeds. Its own calibration does not remove this loss. Retain legacy TTA with legacy metadata until a matched calibrated alternative is validated.

For foreground-trained checkpoints, foreground TTA beats no TTA in both seeds, while comparison with legacy TTA is reported above. Foreground training remains the semantic bug fix (white background is preserved), but this small-backbone screen does not establish a universal score advantage over legacy training. New foreground-trained checkpoints should carry explicit foreground metadata and separate calibration; existing weights must preserve their original contract. No best-cell policy is promoted from this reused matrix.

The full SigLIP spatial adaptation run is separate and uses neither reflection nor TTA; no ConvNeXt outcome changed that preregistered recipe.
