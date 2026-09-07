# Отбор улучшений для бленда

Обзор 219 зарегистрированных первичных JSON: [покрытие и хеши](coverage.json). Все пять сохранённых отправок совпадают с историческими SHA256: [проверка LB-артефактов](lb_identity.json). Дополнительно прочитаны full-refit calibration, single19 ошибки, CPU/3D gates, stacking и calibration audits. Это анализ доступных записей; незарегистрированные или отсутствующие результаты не считаются проверенными экспериментами.

## Подтверждённый контроль

Full-refit SigLIP+DINO 50/50: LB 14.577609820295931, против SigLIP single 13.943729471551295 (+0.633880348744636). Это разные отправки, а не независимый статистический тест, но обе имеют проверенную идентичность CSV. Рецепт: `outputs/full_refit/calibration.json`; исходные validation predictors: old SigLIP finetune и DINOv2 finetune, не более поздний metric SigLIP.

На 3003 объектах fold0 same-fold tuned blend=14.60112655775383; nested calibration с выбором веса=14.321491996784841. Это различающиеся оценки одного development-набора. Backbone/checkpoint selection уже использовал fold0, поэтому нельзя выдавать nested calibration за независимую outer validation.

## Уже испытанное

| Изменение | Сопоставимый результат | Выбор |
|---|---|---|
| Добавление runB и per-class weights к раннему ансамблю | 14.385779 vs 14.288106 held-out calibration | Исторически полезно; пользу поверх SigLIP+DINO нужно измерить отдельно |
| Logistic stacking same-label / cross-label | 14.252436 / 14.054867 vs 14.385779 | Не выбирать |
| Joint weight search / shrink-to-equal | 14.232114 / 14.361989 vs 14.433264 | Не выбирать |
| Cluster gating / shrink gate | 14.327548 / 14.379623 vs 14.433264 | Не выбирать |
| Новый stat CatBoost вместо geometry | 14.421791 vs 14.433264 | Не заменять на основании standalone score |
| Quality-only combiner C=.1 | 14.359665 vs 14.354928, два folds хуже | Прирост недостаточно убедителен |

Источники: `reports/runB_calibration_audit.json`, `reports/stacking_experiment.json`, `reports/joint_blend_audit.json`, `reports/blend_cluster_audit.json`, `reports/stat_features_results.md`, `reports/quality_combiner_audit.json`. Числа разных строк не образуют единый рейтинг: reference/protocol различаются.

## Кандидаты для прямой проверки

Новый metric SigLIP, normal-reflection epoch1, CLIP shaded12, ConvNeXt-L, DINO allblocks и небольшая доля stat/runB. Error diversity в `reports/single19_error_oracle_audit/audit.json` лишь мотивирует проверку; truth-aware исправления ошибок не являются исполнимым блендом. Особенно это важно для слабого DGCNN: высокая отличимость сама по себе не полезна.

Подготовленные TRELLIS/TripoSG/PointNeXt/Point-SAM, заблокированные Dora/PTv3/PointMamba/FCGF и незавершённые Giant/EVA не имеют подтверждённого улучшения бленда. Не включать их как доказанно полезные компоненты.

Результат одинакового cached screen будет записан отдельно; его выбор является exploratory, поскольку fold0 многократно использовался и лучшая из нескольких рецептур выбирается по этому набору. Для продвижения нужен контроль на другом fold или новых OOF. Разрыв local/LB не используется для прогноза балла.

## Итог одинаковой cached-проверки

Результаты: [отдельный запуск](../20260907_blend_selection_fold0_r01/results.json). Три одинаковых multilabel calibration partitions, 3003 fold0 objects, alpha/rule/thresholds fit only вне оцениваемой части. Фиксированные веса; перебора весов на этих строках не было. Baseline — 50% old SigLIP + 50% DINO, crossfit score **14.370635**. Он отличается от старого nested score 14.321492, где внутри fit также выбирался вес смеси.

| Вариант | Score | Δ к контролю | Положительные части / 3 | Условный 95% bootstrap CI для Δ |
|---|---:|---:|---:|---|
| replace_dino_finetune_with_dino_allblocks | 14.418960 | +0.048325 | 2/3 | [-0.137969, +0.249723] |
| replace_siglip_with_normal_reflection_epoch1 | 14.413551 | +0.042915 | 3/3 | [-0.082488, +0.165560] |
| baseline_plus_10pct_stat | 14.409456 | +0.038821 | 2/3 | [-0.059816, +0.130120] |
| baseline_plus_10pct_convnext_large | 14.383905 | +0.013270 | 2/3 | [-0.087087, +0.105077] |
| replace_old_siglip_finetune_with_siglip_metric | 14.351758 | -0.018877 | 1/3 | [-0.216375, +0.163143] |
| baseline_plus_10pct_shaded_clip | 14.350681 | -0.019954 | 1/3 | [-0.129361, +0.083667] |
| baseline_plus_10pct_old_convnext_runb | 14.346013 | -0.024622 | 0/3 | [-0.100205, +0.041307] |

### Выбор

1. **Приоритет подтверждения: normal-reflection SigLIP вместо старого SigLIP**, сохранив DINO и 50/50. Это единственный положительный кандидат с плюсом во всех трёх частях; эффект +0.042915. Нужны дополнительный original fold и full-refit/test probabilities именно этой версии.
2. **DINO allblocks вместо старого DINO**: наибольший pooled прирост +0.048325, но одна часть −0.112302, широкий CI. Второй приоритет, до независимого контроля не заменять production рецепт.
3. **10% stat CatBoost**: 45% SigLIP, 45% DINO, 10% stat. +0.038821 и готовые full-refit test predictions позволяют дешёвую проверку, но одна часть отрицательна. Это добавление поверх нового бленда, оно отличается от ранее неудачной замены geometry в старом ConvNeXt ансамбле.

ConvNeXt-L 10% дал лишь +0.013270, оставляем резервом. CLIP shaded12 10%, старый runB 10% и metric SigLIP replacement не выбраны по этой проверке. Это не доказательство бесполезности при любых весах или label-specific рецептах.

Не соединять выбранные улучшения автоматически: их дельты не складываются, совместный вариант не измерен. Ни один условный CI не исключает ноль. 500 bootstrap resamples учитывают только вариативность объектов при фиксированных обученных моделях и calibrated predictions, не весь selection/training uncertainty. Рейтинг после просмотра восьми рецептов exploratory. **Подтверждённого улучшения LB14.577610 пока нет; текущий бленд сохранить.**
