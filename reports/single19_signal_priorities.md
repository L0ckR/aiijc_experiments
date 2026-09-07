# Приоритет ошибок single SigLIP: common defects внутри quality

Изучены прежние audits до расчёта: старый `error_priorities_siglip.json` относится к BCE14.163815, а не текущему metric14.288070; spatial/dense, generic ranking и joint-consistency probes уже имеют смешанные/отрицательные контролируемые результаты. Ни обучения, ни нового threshold sweep в этом анализе нет; CPU≤2потоков.

## Вес ошибок в итоговых20баллах

Из ранее сохранённых cross-calibrated per-label F1 текущего metric SigLIP и support3003fold0 объектов:

| Метка | Положительных | F1 | Дефицит баллов до идеальной метки |
|---|---:|---:|---:|
| quality | 457 | 0.7252 | **2.7484** |
| simple | 643 | 0.7521 | **0.5152** |
| lowpoly | 369 | 0.6625 | **0.4025** |
| noisy | 849 | 0.8539 | **0.4008** |
| open | 181 | 0.3586 | 0.3752 |
| set | 312 | 0.6771 | 0.3256 |
| abstract | 398 | 0.7630 | 0.3049 |
| artifacts | 145 | 0.3846 | 0.2884 |
| partial | 126 | 0.5630 | 0.1780 |
| intersection | 35 | 0.1022 | 0.1016 |
| scale | 36 | 0.3878 | 0.0712 |

Это разложение потерь, а не достижимый oracle score. Quality+simple+lowpoly+noisy дают4.067из5.712потерянных баллов. Одна только очень низкая F1intersection не делает её главным приоритетом.

## Что именно ломает quality

Для счётчиков использованы **уже сохранённые** recipe thresholds/alpha/rule, без подбора заново. Это same-row-tuned diagnostic, не новая cross-calibrated оценка.

-143 ложноположительных quality,109 ложноотрицательных.
-**112из143 (78.3%)** ошибочно «качественных» имеют истинный simple, lowpoly или noisy. По отдельности47simple,42lowpoly,39noisy; метки пересекаются.
-Только40из143 одновременно имеют хотя бы один правильно распознанный истинный дефект. Значит основной проблемой не является одна лишь постобработка известных дефектов в quality.
-Raw quality AP=.792730. Среди top457 ранжированных объектов334 истинно качественных; в нижней половине ранжирования только1 положительный. Модель знает грубое разделение, но плохо отделяет верхние трудноразличимые negatives.72 ошибочных Qnegative имеют rawp≥.8,80Qpositive rawp≤.2; эти p не следует трактовать как откалиброванную уверенность.

## Что сообщает сильнейший statistical baseline

`models_stat_v1/oof_geometry.csv` — strongest documented statistical CatBoost, общий cross-calibrated OOF12.683681. Взяты ровно те же3003fold0 IDs, проверено совпадение folds. На этих строках saved fixed recipe даёт12.798403 против14.464500 SigLIP; это диагностические tuned scores, не новое подтверждение разрыва generalization.

Geometry исправляет **47из109 quality FN** и **52из143 quality FP** SigLIP. Но153quality ошибок общие, иgeometry ошибается ещё на241объекте, гдеSigLIP прав. Его raw AP ниже SigLIP по **всем11меткам** (quality.62177против.79273). Нет отдельного класса с доказанно более сильным geometry ranking; есть условно иной сигнал на99примерах. Их ID, истинные метки и rawprobabilities сохранены в `single19_geometry_quality_review.csv`.

Feature importance CatBoost указывает на компоненты silhouette (`render_components_max`, `render_largest_std`), изменения нормалей (`adjacent_normal_cos_median`), большие треугольники (`tri_log_area_q99`), `bbox_volume`, welded edge closure. **Все эти признаки уже входят в408columns SigLIP.** Поэтому evidence не обосновывает добавление отсутствующего столбца; гипотеза — недостаточное использование тех же geometric clues нейронной головой. Importance не устанавливает причинность конкретной ошибки. Предложение ансамбля здесь не делается.

## Конкретный следующий CPU gate

Самая узкая новая гипотеза — **train-only quality-negative weighting для simple|lowpoly|noisy**. Сохранить existing independent BCE architecture/features,8epochs и matched seeds42/43; для quality loss дать weight2 отрицательным объектам с объединением этих трёх true train labels,1 остальным Qnegative, затем нормировать веса внутри всех Qnegative до среднего1. Quality-positive и defect losses оставить прежними. Это целенаправленно перераспределяет внимание среди отрицательных quality примеров, а не меняет суммарный вес quality или число параметров; multilabel union не должен удваивать вес пересечений.

Метрики gate: quality AP и общий score с thresholds только calibration; не выбирать вес на screen. Отрицательная/нестабильная delta отвергает эту конфигурацию. Это проверяемая гипотеза из структуры ошибок, не гарантированный способ достичь19. Не повторять generic quality ranking или hard consistency без новой причины: такие probes уже оценивались.

Подробные числа и provenance: `reports/single19_signal_deficits.json`. Best single source: `models_siglip2_metric_finetune_v1/oof_image_fold_0.csv`; исходное cross-calibrated разложение — `reports/single19_metric_recomputed.json`.
