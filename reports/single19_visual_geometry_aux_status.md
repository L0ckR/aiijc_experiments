# Visual-only primitive geometry auxiliary: reject fixed recipe

CPU-only fixed coefficient .1 SmoothL1(beta1), four predeclared targets,
train-only standardization. Single main11-logit model unchanged at inference.
Train1553/cal500/screen1021, seeds42/43,8epochs64; identical allocated/executed
zero-loss auxiliary control. Three tests PASS: train-only target transforms,
zero-control exact original AdamW+RNG, visual-only auxiliary gradients.

| Seed | Zero score | Auxiliary score | Delta | Quality AP delta |
|---|---:|---:|---:|---:|
|42|13.3258751482|13.2631601495|−.0627149987|−.0008849202|
|43|13.6197483379|13.3849795950|−.2347687430|+.0035748359|

Mean **−.1487418708**, paired1000bootstrap95% CI
**[−.3188314122,−.0142697113]**. Both seeds lose total score. Gate false;
no coefficient/target rescue, expanded training or GPU promotion. Completed
in60.43seconds. This is a reused development screen, not final unbiased testing.

Predictions/checkpoints/source hashes/protocol/scaler/targets are saved read-only
in `reports/single19_visual_geometry_aux/`. An independent agent is replaying
saved calibration selections, scores/AP/CI and train-only target preprocessing.
