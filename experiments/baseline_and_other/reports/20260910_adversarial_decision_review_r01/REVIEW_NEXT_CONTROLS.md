# Следующие quality-контроли: критическая инвентаризация

10.09.2026. Проверены код и первичные результаты прежних loss/branch экспериментов, а также provenance подготовленного сравнения с stack7. Нового обучения и оценки replacement-кандидатов в этом review нет. Ниже пять решений; они не требуют дополнительного пользовательского разрешения.

## 1. Не запускать «quality получает половину loss» как новую идею

`src/frozen_view_head.py:130–138` уже реализует `.5 × quality BCE + .5 × support-weighted defect BCE`; частоты берутся из train. Это proxy, а не сама пороговая F1-метрика. Реальные результаты имеются:

| Проверка | Контроль | Изменённый loss | Результат |
|---|---:|---:|---|
| Colab fixed8, seed42 | 13.782449 | 13.303641 | −0.478809 |
| Colab fixed8, seed43 | 13.760507 | 13.472974 | −0.287533 |
| SigLIP, равный бюджет3 epochs, fold1 | BCE 14.221909 | metric BCE 14.232869 | +0.010960 к BCE; убедительного отличия нет |

Источники: `experiments/baseline_and_other/reports/colab_qualityweight_results.json`; связь variant1 с точной формулой — `scripts/colab_context_screen.py:36–39`. Последняя строка — `reports/single19_bce_fold1_final/comparison.json`, ключи `results.*.cross_calibrated`, и `snapshot.json`, где подтверждён равный бюджет. Для BCE−metric условный 95% интервал **[−0.214542; +0.196711]**. У обоих fine-tune использованы выбранные validation-checkpoints после одинакового бюджета; это reused development, не независимая validation.

В Colab JSON не сохранена достаточная идентификация исходного `screen.npz`, чтобы объявлять его точным контролем нынешнего DINO-B+SigLIP concat. Это ограничивает перенос чисел, но не отменяет факт выполненной проверки самой идеи metric weighting. Root принял решение не создавать ещё один generic metric-loss fit.

## 2. Не оправдывать PCGrad уже якобы измеренным конфликтом задач

PCGrad training implementation/results в просмотренных `scripts`, `src` и реестре не найдены. Но **диагностика предпосылки уже проводилась**: `reports/single19_gradient_conflict/audit.json`, runner `scripts/single19_gradient_conflict.py:18–39`.

Исследован сохранённый SigLIP frozen head, обученный40 эпох на fold0+2; использованы1024 его training-объекта,16 batches. На общих project/geometry/hidden-global параметрах во всех четырёх сочетаниях BCE/metric BCE × eval/train-dropout:

- отрицательный общий quality–defect dot: **0/16**;
- совместный шаг против суммы градиентов не увеличивает quality loss в первом порядке: **joint_harms_quality=0/16**;
- средние cosine положительны: **0.1914 / 0.2610 / 0.1602 / 0.2224**;
- optimizer steps=0, checkpoint и state_dict неизменны.

Это не доказывает отсутствие временного конфликта в другом backbone или на траектории нынешнего concat-head. Но старое наблюдение **не поддерживает** утверждение «дефекты подавляют quality, поэтому нужен PCGrad». Если когда-либо возвращаться к gradient surgery, сначала нужна relevant train-only диагностика именно общего текущего head на заранее заданных шагах обучения. У отдельной quality-only головы межзадачного конфликта с дефектами вообще нет. Root принял решение сейчас PCGrad не запускать.

## 3. Разделённые branches и DINO+SigLIP fusion уже испытаны; нынешний эксперт — более узкое отличие

`src/frozen_view_head.py:95–103` — две полностью раздельные trainable головы. В `scripts/colab_context_screen.py:24–25` они реально используются для separate variant1. Первичный `experiments/baseline_and_other/reports/colab_separate_results.json`:

| Seed | Shared control | Separate tasks | Δ score |
|---:|---:|---:|---:|
| 42 | 13.782449 | 12.804935 | −0.977515 |
| 43 | 13.760507 | 13.057530 | −0.702978 |

Это не чистая абляция отрицательного переноса: меняются capacity, инициализация и RNG-потребление. Поэтому результат не закрывает всякую отдельную quality-голову, но запрещает называть разделение branches новым непроверенным принципом.

Есть и точный по именам encoder старый fusion: `experiments/siglip/reports/dinob_siglip_feature_fusion/manifest.json` фиксирует DINO-B336+SigLIP SO400M, eight epochs, width256, обычный11-output BCE,408 активных geometry features. Его `results.json`: **13.717919/13.264310**, quality F1 **0.711765/0.677507**. `scripts/screen_feature_ideas.py:131–136,291–301` объединяет старые descriptors; нынешний эксперт использует per-encoder per-view L2, equal concat, width128, один выход и другой geometry-preprocessing. Само объединение этих encoder не ново; точный текущий рецепт отличается.

Ближайшая отдельная quality-модель другого семейства тоже выполнена: `experiments/tabular/reports/20260907_multimodal_catboost_quality_only_r01/README.md` и `results.json`. SigLIP+DINO+geometry binary CatBoost проиграл matched multitask-control на обоих seed (**−0.287376/−0.074110**), а вариант с Qwen дал **+0.222567/+0.057471**. Нельзя сводить эту историю к тезису «все отдельные эксперты уже провалились».

**Решение:** не строить новую ветку из generic separate/metric/fusion названия. Проверить production-полезность уже существующего uniform quality-эксперта. Его плюс к старому DINO не является доказательством того, что выигрыш вызван устранением gradient conflict: одновременно отличаются входы, архитектура и supervision.

## 4. Сначала допустима фиксированная замена stack7 quality на5890 уже предсказанных объектах

Доступны действительные готовые массивы:

- `experiments/baseline_and_other/reports/20260910_seven_source_error_overlap_r01/output/predictions.npz`:8964 `item_id`, `outer_fold`, `stack_binary` и метки; stack7 получен через outer-held predictions.
- `experiments/dino/reports/20260910_quality_weighted_expert_extended_r01/output_r02/raw_predictions_before_extended_labels.npz`:5890 `item_id`, сохранённые вероятности и binaries обеих uniform голов; все5890 исключены из их train1553/cal500/screen1021.

Для дешёвой оценки utility достаточно **двух заранее названных замен**: final quality seed42 и seed43, все десять stack7 defects неизменны. Использовать уже сохранённые quality-пороги; не переобучать их на5890, не выбирать лучший seed, не добавлять голосование или коэффициенты по увиденному результату. Проверить уникальность/exact ID alignment, источник outer-held stack7 и совпадение меток. Сообщить pooled F1 и score на этих же5890, TP/FP/FN и по outer-fold; основной score — pooled, не среднее несопоставимых F1 отдельных групп.

**Что можно заключить:** полезна ли эта готовая small-train quality-голова как прямая replacement-ветка для готовых outer-held ответов стека на данном subset. **Чего нельзя заключить:** что устранён причинный multitask conflict, что uniform победит после full refit, что это честный causal architecture comparison или новый LB. У сторон различаются размеры/состав train, метки5890 имеют историю. Подстановка quality-битов — диагностический ансамбль, не11-output single model. Остальные3074 predictions старой головы нельзя присоединять как OOF.

Даже отрицательный результат здесь не доказывает бесполезность большего обучения той же головы. Он лишь не поддерживает немедленную замену production на текущие small-train checkpoints.

## 5. Шесть CPU fits на существующих outer splits — уместный следующий контроль, без лишнего nested обучения

Root предложил и рецензент принимает: **uniform only,3 outer folds ×2 seed**, фиксированные нынешние per-view L2/equal concat, width128,8 epochs. Разбиения брать из `experiments/ensembles/reports/20260908_nested_seven_producers_r02/splits.json`: training строго outer development, quality threshold только соответствующий calibration, оценка на outer-held. Train-only пересчитать scaler statistics и positive-class weight; не использовать значения scaler из1553-training для новых folds и не подбирать параметры по outer-held.

Все шесть raw outputs и затем cal-recipes фиксировать до общей оценки held. Главный контроль — конечный quality stack7 на тех же outer-held IDs; DINO/SigLIP собственный quality оставить вторичными сравнениями. Дефектный блок каждого stack7 held ответа сохраняется точно. Не усреднять probabilities разных seed как ещё один кандидат без заранее заданного отдельного протокола. Выбор uniform по прошлым результатам раскрыть: folds имеют историю, хотя fit/cal isolation будет строгой.

Для **прямой замены** конечного quality достаточно этих6 fits: внутренние quality-OOF нужны только если затем обучать метамодель на его прогнозах. При добавлении нового source в learned stack нельзя использовать in-sample outer-dev probabilities; тогда понадобится полный inner-OOF producer и собственная проверка обученного стека. Это отдельная задача, не необходимое условие для быстрого direct-replacement контроля.

Увеличение good_x2 и rare_good повторно не запускать: их роль уже проверена, цель следующего контроля — полезный quality-source, а не новый выбор весов. Компонентный no-extra-visual контроль Terra независимо проверяет другую гипотезу и не является основанием менять quality-протокол во время его исполнения.

Изменён только этот новый review-файл. Центральные документы, конфигурации, данные, процессы и результаты не изменялись.
