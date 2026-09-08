# Nested CPU producer lineage

This directory supplies only the two CPU producers required by the strict nested seven-source stack. `master.json`, split job files and meta evaluation are owned by the coordinating run and are deliberately not created here.

| Source | Historical artifact | Rebuilt input / recipe | Strict-nesting treatment |
|---|---|---|---|
| `stat_current` | `experiments/tabular/models/models_stat_v1/oof_geometry.csv` | `assemble(data/AIC_data, train)` then `cleaned_geometry`; final per-target CatBoost: 800 iterations, depth 6, LR .05, L2 5, random strength .5, Bernoulli/.85, `SqrtBalanced` | Historical `selection.json` was label-selected and is excluded. Every job considers all 808 label-blind cleaned-geometry columns; `FeatureCleaner` removes constants/duplicates using its `fit_ids` only. |
| `convnext_geometry` | Despite its name, `experiments/baseline_and_other/models/models/oof_geometry.csv` is the CatBoost geometry component accompanying the ConvNeXt bundle. | `data/AIC_data/train_features.csv`, 87 raw schema names from `models/catboost.json`; final per-target CatBoost: 1200 iterations, depth 7, LR .045, L2 5, random strength .5, Bernoulli/.85, `SqrtBalanced` | The 87 names are the raw `train_features` feature definition. `FeatureCleaner` constant/duplicate filtering is fit on `fit_ids` only. Historical validation-set early stopping is removed: fixed 1200 horizon is declared before execution. |

The runner never loads the historical OOF CSVs or checkpoints. It reads labels only after slicing canonical labels to `fit_ids`; `predict_ids` labels are not accessed. Raw feature caches are label-free external inputs.

## Cost

Each `stat_current` and `convnext_geometry` job fits eleven fixed-horizon binary CatBoost models. There is no supervised feature search: the historical label-aware `selection.json` is not an input. A two-source CPU job pair therefore makes **22 CatBoost fits**. Across the planned `3 outer × (3 inner + 1 dev)` schedule, the two CPU sources make **264 CatBoost fits**. No parameter, feature-block order, early stopping, or candidate is chosen from calibration or outer-held labels.

## API and artifacts

```bash
.venv/bin/python scripts/nested_seven_cpu_producer.py \
  --config <root-generated-master.json> --job <root-generated-job.json>
```

`master.json` provides `report`, `splits`, `jobs`, `gpu_recipe_file`, `cpu_recipe_file`, `labels`, `folds`, and `model_root`; `data_root` and raw-source lineage live in `cpu_recipe_file`. The runner validates each job against `splits.json` through `src.nested_seven_contract`. A job provides `id`, `source`, `outer`, `inner` (or `null`), `role`, `fit_ids`, `predict_ids`, `seed`, `output_dir`, and `checkpoint_dir`.

A completed job writes `predictions.npz` (`item_id` Unicode and `probability[N,11]` in canonical `TARGET_COLUMNS` order) and `fit_report.json`. The report includes checkpoint paths/hashes, fit/predict ID hashes, full recipe, selector record, preprocessing, source hashes and elapsed seconds.
