# Posthoc TRELLIS simple/scale experts

Labels were chosen after inspecting development-screen AP in the pooled TRELLIS head. This is a descriptive development ablation, not independent evidence. Each replacement threshold is fitted on the 500 calibration rows. All other binary outputs, including already consistency-adjusted quality, remain exactly equal to the zero control.

| Replacement | Delta seed 42 | Delta seed 43 |
|---|---:|---:|
|simple|+0.013092|-0.042709|
|scale|+0.000000|+0.000944|
|simple+scale|+0.013092|-0.041764|

Simple AP improvement did not give robust thresholded F1 gain. Scale yielded zero and +0.000944 score change; retain the measured small effect without claiming an independent improvement. No submission was made.
