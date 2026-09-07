# Формула, измеренные эффекты и новые сабмиты

S = 10 F1(quality) + 10 Σ[n_j F1(j)] / Σ n_j, где n_j — число положительных истинных меток дефекта j на оцениваемых объектах. F1 = 2TP/(2TP+FP+FN). Это support-weighted F1, не macro F1, accuracy или micro F1. Отдельное quality F1 считает позитивным классом good (1). Коэффициенты дефектов зависят от частот конкретного split; максимальный score20.

В train8964 нет противоречий quality ↔ отсутствие всех дефектов; good1372. Несмотря на это, применение OR к ошибочным бинарным прогнозам ухудшило все восемь рецептов. На контроле score14.370635 →13.920509 (−0.450126). Произведение вероятностей отсутствия дефектов не является их совместной вероятностью без предположения условной независимости.

## Точные изменения балла на одинаковом fold0

| Вариант | Δ quality-блока | Δ дефектного блока | Δ score |
|---|---:|---:|---:|
| replace_old_siglip_finetune_with_siglip_metric | -0.019985 | +0.001108 | -0.018877 |
| replace_siglip_with_normal_reflection_epoch1 | +0.014709 | +0.028207 | +0.042915 |
| baseline_plus_10pct_stat | +0.019743 | +0.019077 | +0.038821 |
| baseline_plus_10pct_old_convnext_runb | -0.057568 | +0.032946 | -0.024622 |
| baseline_plus_10pct_shaded_clip | -0.008949 | -0.011005 | -0.019954 |
| baseline_plus_10pct_convnext_large | -0.025291 | +0.038561 | +0.013270 |
| replace_dino_finetune_with_dino_allblocks | +0.050132 | -0.001807 | +0.048325 |

Normal reflection: главные положительные вклады lowpoly +.015951, quality +.014709, set +.006697; open −.007140. DINO allblocks: quality +.050132, совокупный дефектный блок −.001807 несмотря на улучшение noisy/simple. Stat10: simple +.024814 и quality +.019743; lowpoly −.013246. Это изменения score-вкладов, не сырые F1-дельты. Полная таблица precision/recall/TP/FP/FN/F1/веса/вклада в results.json.

На fold0 +.01 F1 качества даёт +.10 балла; noisy +.027440, simple +.020782, abstract +.012864, lowpoly +.011926, set +.010084, open +.005850, artifacts +.004686, partial +.004072, scale +.001164, intersection +.001131. Это чувствительность формулы, не прогноз обучаемости или LB.

## Подготовленные сабмиты

1. [45% SigLIP +45% DINO +10% CatBoost](../20260907_fullrefit_stat_pair_r01/submission_stat10.csv): local crossfit14.409456 (+.038821).
2. [Stat10 только для дефектов, quality из текущего LB baseline](../20260907_stat10_defects_only_r01/submission.csv): local14.389713 (+.019077). Постфактум выбранная абляция блоков, не независимая валидация.

Оба на фактических full-refit predictions (каждый компонент8964 train objects), 669 test IDs, 11 бинарных меток; независимо восстановлены по источникам и рецептам. Изменены48 ячеек/44 объекта и44 ячейки/41 объект относительно текущего LB CSV соответственно. Между новыми сабмитами различаются только4 quality-решения. Старый CSV не перезаписан; LB новых вариантов неизвестен.

5% CatBoost проверен и сохранён как отрицательная абляция:14.329862 (−.040773); его не выбираем для отправки. Test caches normal-reflection и DINO allblocks отсутствуют; данный экспорт не выдаёт stat-варианты за эти модели. Дельты на reused development fold и их условные интервалы не гарантируют улучшение LB.

## План

[Подробный план по смыслу меток](../20260907_label_semantics_plan_r01/README.md): сначала matched semantic good/bad quality residual, затем noisy residual с учётом кривизны, далее semantic-relative simple/lowpoly и только потом open/set experts. Каждая гипотеза проверяется отдельно против точного бленда, с train-only fitting признаков/соседей и раздельными fit/calibration/evaluation. До дорогих новых моделей приоритет — подтверждение normal-reflection/allblocks/stat на другом original fold; старые development folds не становятся pristine от перекрёстной калибровки.
