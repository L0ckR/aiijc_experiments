# Packed SFT defect experts: fixed complementarity check

Completed after both packed-QA SFT prediction files were available. The protocol was prepared before SFT task scores:90% saved frozen-SigLIP probabilities plus10% SFT, for either semantic-four (abstract/partial/set/simple) or all ten defects. Quality and all untouched label decisions stay exactly equal to the baseline. Thresholds for changed labels use only500 calibration objects; evaluation uses1021 previously used development objects.

| Seed | Arm | Baseline | Candidate | Δ score | Conditional95% CI |
|---|---|---:|---:|---:|---|
| 42 | semantic_four | 13.625639 | 13.626572 | +0.000933 | [-0.041112, +0.039100] |
| 42 | all_defects | 13.625639 | 13.621101 | -0.004538 | [-0.051442, +0.040115] |
| 43 | semantic_four | 13.546130 | 13.547640 | +0.001510 | [-0.022055, +0.025779] |
| 43 | all_defects | 13.546130 | 13.505741 | -0.040389 | [-0.073948, -0.004835] |

Semantic-four adds effectively zero score. All-defects is negative for both seeds, including a negative conditional interval for seed43. This recipe does not supply useful measured complementarity and is not promoted. Artifacts remain available; this result does not reject every possible VLM recipe.

All four quality decisions exactly replay the baseline. The evaluator verifies canonical target columns, exact candidate sample order and probabilities in[0,1]; source hashes match the saved manifest, labels, config, script, baselines and candidates. The500-draw paired intervals are conditional and do not adjust for reuse of the development screen.

[Results](results.json), [card](experiment.json), [config](config.json), [command](command.txt).
