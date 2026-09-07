# Seed-mean bagging checks

This CPU-only evaluation averages two raw probability matrices before calibration. It never averages thresholds or binary predictions. Every resulting baseline and candidate receives its own `optimize_quality_blend` fit on calibration500; screen1021 is evaluation only.

| Fixed check | Score delta | Quality AP delta | Paired 95% CI |
|---|---:|---:|---:|
| SigLIP .9 + Qwen quality .1 | -0.044182 | +0.004882 | [-0.150110, 0.000000] |
| SigLIP .8 + Qwen quality .2 | -0.088667 | +0.002627 | [-0.302653, +0.088264] |
| Dense top8 mean vs dense-zero mean | -0.106052 | +0.003656 | [-0.312046, +0.092942] |

The two Qwen checks retain the mean-SigLIP defect binaries exactly. All candidates improved quality AP but lowered the descriptive screen score, so none is promoted. This tests variance reduction on reused development predictions, not a new trained model or an average of seed scores.

[Experiment card](experiment.json), [configuration](config.json), [command](command.txt), [results](results.json).
