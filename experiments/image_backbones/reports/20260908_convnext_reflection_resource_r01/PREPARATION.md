# Controlled legacy ConvNeXt reflection

Prepared, not executed on dataset/GPU. External cached ImageNet backbone strict CPU load passed. Three targeted unittest checks passed: uint8 versus normalized reflection equivalence at background boundary, paired deterministic coin schedule, strict pretrained state loading. CLI --help passed; all first16 train PNG paths exist.

Exactly the original MultiViewNet architecture, raw six views, bilinear224 resize and ImageNet normalization. This is not a historical score reproduction: fixed manifest3074 and train-only median/mean/std replace old missing-value fill0; no competition-trained initialization. This preprocessing is identical across all arms. Full training uses three epochs with fixed last checkpoint, no early stopping; random task heads and train order match per seed across reflection modes. External ImageNet head.fc is removed, all remaining backbone tensors load strictly.

Resource first16 train only, one epoch in each of three modes, three TTA predictions per resulting model; no calibration or competition metric. Full plan six fits (three modes × two seeds), each three epochs, followed by three TTA modes with separate cal500 calibration. Geometry scaler fitted on1553 training rows only. All18 final scores use reused screen1021; no independent-dataset interpretation or held-driven selection. BF16 forward with FP32 loss, AdamW head3e-4/backbone6e-5, wd2e-4, cosine3, sqrt-balanced BCE, gradient clip5.

Batch4/eval8 proposed; resource measurement must establish real memory/time before full launch. Full deadline7200s is a safety budget, not measured ETA. No GPU launch was made in preparation. SigLIP draft is unexecuted and outside this comparison.
