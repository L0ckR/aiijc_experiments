# Shaded-CLIP residual matched control

All four fixed 40-epoch CPU fits completed in 80.98 seconds. The zero arm replayed the historical PointNeXt zero raw predictions and, after calibration, its binaries exactly; every saved checkpoint also replayed exactly on CPU. Raw outputs for all four arms were saved before calibration labels, and recipes/binaries were frozen before screen labels.

| seed | zero score | shaded score | shaded − zero | quality-F1 delta | weighted-defect-F1 delta |
|---|---:|---:|---:|---:|---:|
| 42 | 13.258241 | 13.759282 | +0.501040 | +0.043591 | +0.006513 |
| 43 | 13.246770 | 13.428298 | +0.181528 | +0.002722 | +0.015431 |

The fixed shaded branch is positive in both seeds on this reused screen split. It is a normal-map-derived descriptor residual, not new raw data or a standalone CLIP benchmark. This result does not select a seed, authorize blending/refitting/submission, or establish independent validation; any frozen extension requires a separately registered protocol.
