## Дополнение: структура экспериментов и корневые aliases — 2026-09-07

- Применён `challenge-experiment`; обязательный workflow закреплён в `AGENTS.md`.
- Проверены 581 исходный перенос: target и inode/device совпали с манифестом, битых симлинков до очистки не было.
- По запросу пользователя удалены 50 симлинков только в корне: 48 каталогов моделей и 2 CSV. Все физические цели сохранены; корневых симлинков осталось 0.
- Точная таблица и результат проверки: `experiments/root_alias_retirement.json`. Первоначальный `experiments/path_migration.json` сохранён как исторический снимок.
- Центральные README/реестр используют реальные пути. Поддерживаемые локальные CLI переводят известные старые model aliases явно через `scripts/experiment_paths.py`. Исторические конфигурации, закреплённые пакеты и автономные Colab/dist payload не переписаны; для старых локальных рецептов нужна замена путей по таблице.
- Giant watcher/transport/collector и EVA watcher проверены по `/proc`: текущая цепочка не зависит от удалённых aliases; PID и времена старта сохранены после удаления. Это проверка локальных процессов, не утверждение об удалённом обучении.
- Добавлены карточки CPU-проверок PTv3, PointMamba и FCGF; ссылка Point-SAM обновлена на v2 и повторный аудит. Классификационных scores у этих CPU-проверок нет.
- `reports/` aliases и реальные `reports/single19_*`, `models_research/` сохранены. Временных `*.tmp/*.bak/*.orig/*.rej` не обнаружено; рабочие Python caches не удалялись.

# Repository cleanup and submission status — 2026-09-05

Historical status at cleanup time. A later statistical-feature campaign has
since completed a separate all-data CatBoost refit; see
`reports/stat_features_results.md`. The old neural ensembles below remain
fold-trained, and the target 15.64576 remains unmet.

## Available submissions

- `outputs/submissions/best_oof.csv`: byte-for-byte copy of historical
  `submission_topology_logloss_platform.csv`. Recipe:
  `models/ensemble_topology_logloss.json`. OOF score 14.54900340461287,
  with weights and thresholds selected on OOF. Held-out calibration score
  14.451139609147605; not fully nested validation.
- `outputs/submissions/verified_cv.csv`: byte-for-byte copy of
  `outputs/fp32_replay/submission.csv`. Recipe:
  `outputs/fp32_replay/ensemble.json`. OOF score 14.535634963033335;
  cross-device inference verified previously on Colab T4.

Both files predict 669 test objects. Neither is a full-training refit.
The numerical OOF maximum is reported separately from the previously selected
cross-device reference; this cleanup does not promote or retrain a model.
The requested 15.64576 local target remains unmet.

## Cleanup

Root `submission*` files are moved without deletion into
`archive/submissions_2026-09-05/`, retaining original names and bytes.
Executable references in packaging and historical FP32 replay were adjusted.
Historical reports/manifests retain original provenance paths.
Data, weights, experiment logs, cached predictions and notebooks are preserved.
Generated directories are excluded from Git; no commit was made.

## Missing requested artifact

There is no checkpoint trained on all 8964 objects after model selection, and
therefore no submission from such a checkpoint to show. `train.py --fold -1`
means train all CV folds, NOT train a single model on the full dataset.
A real full-data refit requires a dedicated training path, a fixed training
duration selected using validation, training each selected ensemble component
on all training objects, and fresh inference with the frozen OOF recipe.
Its test predictions may differ; it cannot inherit an independently measured
score of 15.64576 or be evaluated against its own training labels.
