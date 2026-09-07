# Fixed Qwen quality blend against frozen SigLIP

Two predeclared quality-only mixtures use frozen selected SigLIP probabilities with a Qwen quality expert. All ten frozen-SigLIP defect binaries replay exactly. Calibration fits `optimize_quality_blend` only on calibration500; screen1021 does not select a recipe.

| Recipe | Seed42 delta | Seed43 delta | Quality AP direction |
|---|---:|---:|---|
| .9 SigLIP + .1 Qwen quality | +0.081967 | -0.063385 | up in both seeds |
| .8 SigLIP + .2 Qwen quality | -0.003300 | +0.092562 | up in both seeds |

Score signs differ across seeds and every paired-bootstrap interval contains zero. Neither fixed recipe is promoted. The result only establishes a weak descriptive complementarity signal for quality ranking, while keeping defects unchanged.

[Experiment card](experiment.json), [configuration](config.json), [command](command.txt), [results](results.json).
