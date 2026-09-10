# Frozen shaded-CLIP 5890 transfer check

All four completed screen checkpoints were evaluated without fitting, recalibration, or threshold changes on the canonical 5,890-ID complement. Each checkpoint passed exact B64 CPU reload and first-64 calibration raw/binary replay gates before the complement prediction artifact was frozen. The complement has prior development history and is not pristine validation.

| seed | zero score | shaded score | shaded − zero | quality-F1 delta | weighted-defect-F1 delta |
|---|---:|---:|---:|---:|---:|
| 42 | 13.014295 | 13.266252 | +0.251957 | +0.013020 | +0.012175 |
| 43 | 13.196696 | 13.195928 | −0.000769 | −0.006868 | +0.006791 |

The fixed transfer result is mixed because seed43 is nonpositive. It preserves all four outcomes and does not select a seed or authorize promotion, refit, blending, test inference, or submission.
