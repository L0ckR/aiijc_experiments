# Task-conditioned VLM head results

Frozen Qwen2-VL task representations were extracted without target labels. The three ordered slots are end-of-prompt, last-eight-text-token mean, and image-token mean at the last layer. Under causal attention only the two text slots can incorporate the later task definitions; image tokens cannot.

Train 1553 / calibration 500 / screen 1021; fixed 8 epochs and seeds 42/43. This is a reused development screen. All models use selected masked geometry. Three distinct slots are flattened rather than treated as interchangeable views.

| Arm | Score 42 | Score 43 |
|---|---:|---:|
|baseline|13.325875|13.619748|
|zero|13.205323|13.701321|
|conditioned|13.374891|13.618013|
|standalone|12.835144|12.875003|

Matched conditioned minus zero: +0.169567 / -0.083308, mean +0.043130. The seeds disagree. Quality AP deltas −0.020097 / +0.004378. No promotion or independent gain claim.

| Label | AP delta 42 | AP delta 43 |
|---|---:|---:|
|OUTPUT:abstract|+0.027167|+0.045074|
|OUTPUT:artifacts|+0.010943|-0.014577|
|OUTPUT:intersection|+0.009172|-0.000843|
|OUTPUT:lowpoly|-0.003489|+0.004735|
|OUTPUT:noisy|-0.001049|-0.001993|
|OUTPUT:open|-0.014829|-0.029600|
|OUTPUT:partial|+0.030813|+0.023460|
|OUTPUT:scale|-0.000286|-0.022812|
|OUTPUT:set|+0.004824|+0.025285|
|OUTPUT:simple|+0.006920|+0.005388|
|OUTPUT:quality|-0.020097|+0.004378|

Abstract, partial, set and simple AP improved in both seeds; geometric open/noisy did not. These are descriptive per-label results and could inform a separately declared development ablation. Standalone includes numerical geometry and excludes SigLIP.

All eight arms completed in 24.79 seconds. Paired initial parameter hashes match per seed. Saved predictions include both calibration and screen IDs. Baseline observed here differs from some historical heads; causal comparisons use the paired zero arm.
