# Corrected CPU head update regime

This correction preserves the two fixed extra-head update arms from r01 and repairs only seed43 warm-head construction. The original `visual_lora_screen.py` contract advances a shuffled `DataLoader` generator over eight warm epochs; r01 instead repeated one fixed order. Seed42 uses the exact saved warm checkpoint.

| Seed | Warm | B1 / acc4 | Delta | B1 / acc64 | Delta |
|---|---:|---:|---:|---:|---:|
| 42 | 13.625639 | 13.469885 | -0.155754 | 13.654452 | +0.028812 |
| 43 | 13.546130 | 13.401077 | -0.145053 | 13.492941 | -0.053188 |

The direct acc64-minus-acc4 scores are +0.184566 and +0.091865, but both paired-bootstrap intervals contain zero. Every extra epoch changes gradient accumulation and optimizer-step count together; this is not a causal batch-size experiment. B1/acc64 is retained only as a conservative regime candidate, not promoted. The corrected seed43 warm score matches the historical selected baseline.

Run time was 31.214 CPU seconds with four threads. Training used 1553 rows; `optimize_quality_blend` used only 500 calibration rows; 1021 screen rows were evaluation only. Source hashes and per-arm prediction/model artifacts are recorded in [results.json](results.json). r01 remains available as within-seed evidence but is not an exact seed43 warm reproduction.

[Experiment card](experiment.json), [configuration](config.json), [command](command.txt), [results](results.json).
