# Stack7 train-only distillation into one SigLIP student

Execution completed once. The model output in this experiment is one `FrozenViewHeadV2` student; Stack7 supplied dev-only probability targets during training and is not used for student inference.

The teacher meta state was fitted on its outer dev labels. Therefore the teacher target is meta in-sample on dev, not cross-fitted at the meta level. These are reused-development outer folds, not an external validation or a promotion decision.

## Primary pooled outer-held result

| Seed | Hard score | KD score | KD − hard | Quality F1 delta | Weighted-defect F1 delta | Stratified bootstrap 95% |
|---|---:|---:|---:|---:|---:|---|
| 42 | 13.273136 | 13.921632 | +0.648496 | +0.040440 | +0.024410 | [+0.495477, +0.794811] |
| 43 | 13.361169 | 13.865476 | +0.504307 | +0.028538 | +0.021892 | [+0.357468, +0.655340] |

## Outer-fold deltas

| Outer | Seed | KD − hard score | Quality F1 delta | Weighted-defect F1 delta |
|---|---:|---:|---:|---:|
| 0 | 42 | +0.552121 | +0.035573 | +0.019639 |
| 0 | 43 | +0.421384 | +0.022262 | +0.019877 |
| 1 | 42 | +0.753552 | +0.049215 | +0.026140 |
| 1 | 43 | +0.457393 | +0.021961 | +0.023778 |
| 2 | 42 | +0.598212 | +0.036164 | +0.023657 |
| 2 | 43 | +0.617555 | +0.041777 | +0.019978 |

## Execution evidence

- 12 fixed fits completed in 456.399 seconds.
- Every saved student checkpoint was reloaded on CPU and reproduced its cal+held raw probabilities with maximum absolute difference 0.0.
- Teacher input, before any student label: `teacher_inputs_before_labels.npz`, SHA-256 `0cf1c325c53bd330a2f2cb59a3d0d534c79449721cd711ef481b40902faa0106`.
- All 12 raw prediction/replay records before calibration labels: `raw_all_twelve_before_calibration_labels.npz`, SHA-256 `5923e2d588589e85586bb7d049ff9483b9001d633828c3955e4a81f239fc50c9`.
- All calibration recipes and binaries before held labels: `recipes_binaries_before_held_labels.npz`, SHA-256 `9d2c9f26956b8a976b2aa182781f32b639b08192af3099be56b1d2604b1da135`; `calibration_recipes.json`, SHA-256 `60c8751aab0e544d113638f772dd820b01222cd0220cdfc4876ada2bd0697392`.
- Primary results: `output/results.json`, SHA-256 `70f9598d3fb957ff7e2a4b4b64a096c898354d238e8b27dd15a090f1ff73739d`.
- `predictions.npz` contains explicit `o{outer}_item_id` arrays for each cal+held raw tensor and canonical `pooled_item_id`/`pooled_outer_fold` for pooled arrays.

## Limits

- The Stack7 teacher was reconstructed from 63 pinned inner-producer outputs and matching meta states. It did not use outer cal/held targets for student loss, but its dev targets are not per-row cross-fitted meta predictions.
- The calibration/held staging separates labels within each outer workflow after all student raw tensors and then all recipes/binaries were frozen.
- No full refit, test inference, submission, threshold selection across seeds, or inference blend was produced. Independent artifact audit remains the next decision gate.
