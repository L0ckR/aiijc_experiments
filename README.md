# AI Challenge 2026 — 3D Mesh Quality Control

[Каталоги экспериментов по семействам](experiments/README.md) · [Статусы и результаты](reports/EXPERIMENTS.md)

> **Актуальный реестр кампании:** [reports/EXPERIMENTS.md](reports/EXPERIMENTS.md).
> Он отделяет живые процессы, подготовленные T4-пакеты, блокеры и отклонённые
> гипотезы. Исторические разделы ниже сохранены как provenance.

## Актуальные эксперименты

[Единый реестр](reports/EXPERIMENTS.md) включает ансамбли, single-модели и исторические результаты. Лучший записанный LB: 14.583071 (full-refit stat10 только для дефектов, quality от SigLIP+DINO). Цель single-model >19 пока не подтверждена. Следующие разделы описывают исторические рецепты, их даты и ограничения.

## Исправления геометрии и инференса (2026-09-08)

После [повторного review](experiments/baseline_and_other/reports/20260908_repository_score_fixes_r01/experiment.json) новые обучения используют `scripts/train_v2.py` (обязательный новый `--output`), `scripts/finetune_dinov2_v2.py` и для будущей nested-кампании `scripts/nested_seven_gpu_producer_v2.py`. Последний требует отдельно зарегистрированный master с `training_contract_version=2` и хэшами новых источников. Они взвешивают microbatch по числу объектов, проверяют успешные optimizer updates и используют заранее заданную последнюю эпоху. Продолжение ConvNeXt по недостающим фолдам проверяет хэши данных, кода и сохранённых артефактов. Старые runner-файлы закреплены работающей очередью; её рецепт сохраняется до завершения.

`train_v2.py` сохраняет совместимый `calibration.json`, явно отмечая подбор порогов на OOF как описательную оценку. Fine-tune от готовой supervised-головы сам по себе не доказывает OOF: её происхождение и исключение оцениваемых объектов нужно подтвердить отдельно. Новые checkpoint и калибровки содержат `precision_contract`; `predict.py` отклоняет несовпадающие или частичные декларации. Полностью исторические файлы используют явно записанные в runtime-отчёте прежние training-настройки; `--disable-tf32` остаётся явным режимом исторического FP32 replay.

`predict_stat_features.py` требует все сохранённые признаки. `validate_submission.py` отдельно проверяет список `test.csv`, покрытие PNG и бинарные ответы; `--test-ids` задаёт явный список для нестандартного расположения данных. `scripts/package_solution.py --dry-run --manifest-out <path.json>` проверяет обязательный состав **исторического ConvNeXt FP32** пакета по каноническим путям. Это отдельный пакет от best-stat10. Реальный архив создаётся с `--out <path.tar>`; исходные PNG/NPZ поставляются отдельно.

Новые проверенные реализации: `src/stat_features_v2.py` выбирает точки по площади всей допустимой поверхности; `src/mesh_geometry_v2.py` считает полную топологию и геометрические интегралы с явными индикаторами доступности. Их отдельные cache, команды и сравнения записаны в [реестре](reports/EXPERIMENTS.md). Старые cache и скрипты извлечения сохраняют историческую семантику. Смешивать одноимённые старые и новые признаки без версии нельзя.

В `scripts/train_v2.py` новые запуски по умолчанию используют `--normal-flip-mode foreground --tta-mode foreground`: отражение нормалей сохраняет фон. Для контролируемого сравнения доступны также `none` и `legacy`. Режимы сохраняются в checkpoint и калибровке. Новая калибровка использует float64-пороги без clipping и сохраняет версию optimizer; исторический `src.metrics` оставлен для воспроизведения старых экспериментов. Старые модели без этих полей воспроизводят legacy-режим; `predict.py --no-tta` требует соответствующей калибровки. Изменение TTA требует новых OOF-прогнозов и порогов — старые пороги не переносятся автоматически.

Инференс заранее проверяет полный набор ожидаемых фолдов, порядок классов, калибровку, режим TTA и SHA256 всех компонентов при наличии `inference_manifest.json`. Неполный ансамбль останавливается с ошибкой; `--image-only` явно выбирает собственную image-калибровку. Список объектов проверяется по `--test-ids` или `data/test.csv`: потерянные/повторяющиеся PNG и строки геометрии вызывают ошибку до инференса. Количественные результаты и оставшиеся проверки описаны в [ANALYSIS.md](ANALYSIS.md).

## Current results (2026-09-05)

The statistical-feature CatBoost has now been refitted on all 8964 training
objects. The older, higher-scoring neural ensembles still use fold-trained
experiments/baseline_and_other/models/models, each fitted on approximately 2/3 of the data. The requested local
target of **15.64576 is not reached**.

| Artifact | OOF score (tuned on OOF) | Training |
| --- | ---: | --- |
| `outputs/submissions/best_oof.csv` | 14.549003 | ConvNeXt ensemble + topology Logloss CatBoost, 3-fold |
| `outputs/submissions/verified_cv.csv` | 14.535635 | ConvNeXt ensemble + original CatBoost, 3-fold; Colab-verified |
| `experiments/tabular/models/models_stat_v1/full_train/submission.csv` | 12.827512 | Statistical-feature CatBoost; genuine 8964-object refit after OOF |

Statistical campaign: 807 candidate features; triangle and six-view render
blocks retained, local-covariance and ratio blocks rejected by screening.
Control-fold gain: +0.985848. Strong CatBoost cross-calibrated score: 12.683681.
It improves standalone CatBoost but does not improve the existing ensemble's
held-out-calibration score. See `reports/stat_features_results.md` for ablations,
limitations and `reports/stat_features_research.md` for related work.

```bash
python scripts/build_stat_features.py --workers 6
python scripts/experiment_stat_features.py
python scripts/predict_stat_features.py
python scripts/validate_submission.py experiments/tabular/models/models_stat_v1/full_train/submission.csv --data data
```

These are test predictions, not scores measured on test labels. For the two
neural ensembles, in the same
held-out calibration protocol (including quality-blend refitting), the two
recipes score 14.451140 and 14.433264 respectively. This is not fully nested
validation. The verified recipe scores 14.463664 under the separate protocol
that fixes its quality blend and only refits thresholds.

Old root submissions are preserved in `archive/submissions_2026-09-05/`.
Model directories now use the canonical paths in `experiments/`. Historical
configuration paths can be translated using `experiments/root_alias_retirement.json`. Generated model/output/archive directories are ignored
by Git; source, tests and reports remain visible. Existing `dist/` bundles are
historical snapshots, not rebuilt by this cleanup.

See `reports/repository_cleanup.md` for artifact provenance and remaining work.

Reproducible competition solution for multi-label mesh-defect detection. The pipeline ensembles:

1. a shared ImageNet-22k ConvNeXt encoder applied independently to all six 512×512 views;
2. attention/mean/max/std pooling across views;
3. a neural branch over topology, shape, and render-occupancy statistics;
4. per-label CatBoost experiments/baseline_and_other/models/models over the same interpretable statistics;
5. out-of-fold per-label ensemble weights and exact F1 threshold optimization.

Internal training labels match the organizer training CSV (`OUTPUT:*`). Platform submissions use plain names (`abstract`, ..., `quality`), without the `OUTPUT:` prefix. Quality is learned directly and blended with the probability of no defects; binary quality is not forced to equal the absence of all predicted defects.

## Historical end-to-end run

The commands below document the historical recipe. New registered runs use the v2 entrypoints described above and a fresh output directory.

Python 3.11–3.12 and a CUDA GPU with at least 12 GB VRAM are recommended.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py --out data
python scripts/build_features.py --data data --workers 8
python scripts/train.py --data data --folds 3 --epochs 8
python scripts/train_geometry.py --data data --folds 3
python scripts/calibrate.py --data data --models experiments/baseline_and_other/models/models
python scripts/predict.py --data data --models experiments/baseline_and_other/models/models --out submission.csv
python scripts/validate_submission.py submission.csv --data data
python scripts/build_presentation.py --data data --models experiments/baseline_and_other/models/models --out presentation.pdf
```

The first command downloads the organizer's 28.6 GB uncompressed TAR archive and safely extracts it. All later commands discover the nested `AIC_data/` folder automatically.

## Outputs

- `experiments/baseline_and_other/models/models/fold_*.pt`: image/geometry neural ensemble checkpoints.
- `experiments/baseline_and_other/models/models/catboost/fold_*/*.cbm`: geometry experiments/baseline_and_other/models/models.
- `experiments/baseline_and_other/models/models/oof_*.csv`: out-of-fold probabilities used only for calibration.
- `experiments/baseline_and_other/models/models/ensemble.json`: learned blend weights and thresholds.
- `submission.csv`: final binary predictions in organizer column order.
- `notebooks/visualization_notebook.ipynb`: image and topology explanations.
- `presentation.pdf`: measured OOF results and full technical narrative.

## Reproducibility

The selected cross-device reference is `outputs/fp32_replay/submission.csv`.
It matches the actual Colab T4 CSV byte-for-byte (669 objects, 7359 labels),
SHA256 `c2927f42c3c22cd5ccbb8505be84cd2396cc31ea3461b08afde8a285ffd9b122`.
Use `python scripts/reproduce_final.py` for full checkpoint inference with
TF32 disabled, or `python scripts/reproduce_final.py --cached` to check only
the saved-probability export. The latter is not full inference. Full runs write
isolated caches to `outputs/final_replay` and refuse to overwrite that directory.
Historical root submissions are preserved, not the current cross-device reference.
Leaderboard performance remains unverified; see `reports/fp32_colab_comparison.json`.

The split uses iterative multilabel stratification with `seed=42`. Fold assignment, OOF predictions, checkpoint configuration, feature normalization, blend weights, and thresholds are persisted. Training enables deterministic cuDNN operations. Final inference averages all folds and normal-map-aware horizontal-flip TTA (the X-normal channel is inverted after reflection).

The default 320 px setting is chosen because defect visibility matters. If Colab runs out of GPU memory, reduce `--batch-size` before reducing `--image-size`; this does not alter the model definition or checkpoints.

## Metric

The local implementation is exactly:

```text
10 * F1(quality) + 10 * F1(artefacts, average="weighted")
```

OOF score estimates generalization but cannot prove a leaderboard score. Keep the exact submitted `submission.csv`, ensemble config, and checkpoints together so the platform result remains reproducible.
