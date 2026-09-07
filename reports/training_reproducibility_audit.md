# Training reproducibility audit

Inference and visualization passed the full clean Colab bootstrap. This audit
does not extend that claim to training.

The training notebook downloads the full official archive, creates an isolated
training workspace, rebuilds features, trains three ConvNeXt families and
CatBoost, recalibrates on OOF predictions and exports/validates a new submission.
The referenced training, calibration and prediction entry points exist; their
CLI arguments and output filenames were inspected against the notebook.

One provenance bug was fixed: geometry training now writes
`catboost_training_config.json`, instead of overwriting the neural model's
`training_config.json` in the shared model directory.

Remaining evidence gaps:

- The full training notebook has not been executed in Colab.
- Historical neural training_config files are absent in the three selected
  model directories. The notebook discloses that its recipe is not proven to
  reconstruct the historical weights. Do not invent missing experiment settings.
- Forward/backward memory requirements of all training recipes on T4 have not
  been measured by the inference-only Colab verification.
- The requested leaderboard score/rank has not been supplied or verified.

A successful short training smoke test would test execution and memory, not
prove full training completion or exact historical-weight reconstruction.

## CPU synthetic step check completed

`scripts/smoke_training.py --device cpu` finished with exit 0. Tiny (224 px),
Small (320 px), and Base (320 px) each completed two forward/backward/AdamW
steps with finite losses and gradient norms. Batch size 1, six views, synthetic
inputs, random initialization (`pretrained=False`). Report:
`reports/training_step_smoke.json`. This does not cover pretrained downloads,
real data loading, full training, mixed precision, or T4 memory requirements.
