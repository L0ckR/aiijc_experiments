# Почему single остаётся около14: аудит данных и обучения

Read-only CPU audit, максимум2 вычислительных потока. GPU/обучение/исторический подбор порогов не запускались. Исследованы текущие model/data/fine-tune paths и небольшие реальные выборки.

## Главный вывод

Новой ошибки labels/folds/geometry/image-layout, которая объясняла бы недостающие≈4.7балла, не обнаружено. Есть сильное свидетельство **переобучения головы**, а не её недообученности. Есть конкретное ограничение адаптации SigLIP: frozen patch embedding и frozen pretrained attention pooling; это гипотеза для отдельного bounded experiment, не доказательство причины потолка.

## Проверки фактических данных

- Первые8 реальных PNG имеют1536×1024px и точно делятся row-major на6видов512×512. На выходе actual dataset/cache_transform —6×3×384×384, SigLIP RGB нормализован в[-1,1], без crop. Foreground occupancy различается по видам и сохраняется.
- Все8964 item_id уникальны; метки бинарные, порядок в dataset совпадает с `TARGET_COLUMNS`, quality последняя. Foldcounts:0=3003,1=2965,2=2996. CSV `Unnamed:0` не включается в targets/geometry.
- На сохранённом fold1 head проверены408 имён и порядок geometry; восстановление median/mean/std и dataset-array совпало точно, значения конечны. Доля значений, обрезанных на±10, всего0.03046%. Совпадения target names с feature names нет.
- Независимый CPU replay32 validation rows через saved frozen head, cache features и восстановленную geometry воспроизвёл сохранённые11 probability columns: max absolute error **2.88e-8**, mean2.26e-9. Это сильная проверка правильного ID/column alignment и переноса geometry preprocessing.
- SigLIP descriptor корректно объединяет pretrained attention pool1152 и mean patch tokens1152; CLS у него нет. Normalization mean/std=.5 соответствует cache config. Последовательность преобразований frozen extraction и image fine-tune совпадает при disabled flip.

## Обучение действительно идёт, но validation насыщается

| Recipe | Лучший ранний train loss / val score | Последний train loss / val score |
|---|---|---|
| Frozen SigLIP fold0 | epoch3:0.274417 /14.234943 | epoch40:0.004216 /13.784147 |
| Frozen SigLIP fold1 | epoch3:0.269962 /14.424238 | epoch40:0.003959 /13.853599 |
| Metric image fine-tune fold0 | epoch1:0.27001 /14.454258 | epoch3:0.11743 /14.425093 |

Metric fine-tune максимумval14.464500 приходится наepoch2 приtrainloss0.19019. Trainloss резко падает, validation не растёт. Низкий train BCE сам по себе не является измеренным train F1, но это убедительно против гипотезы «нужно просто дольше обучать ту же голову». Показанные val scores — записанные same-row metrics, не новые cross-calibrated результаты.

## Репрезентация и реальные ограничения

В best metric checkpoint429,376,913 сохранённых параметрических элементов. По текущему правилу unfreeze trainable62,080,529: последние4 из27 transformer blocks, finalnorm и joint head. Patch embedding885,888 и pretrained attention pooling15,238,352 остаются frozen. `.eval()` у backbone отключает stochastic training behavior, но не градиенты; `requires_grad=True` поздних блоков и optimizer parameter groups заданы корректно.

Поэтому последнее представление адаптируется к меткам, но его pretrained pooling остаётся фиксированным. Пространство финальных patch tokens также сжимается в mean/pool перед head. Это реальные architectural bottlenecks, однако dense8×8 matched confirmation уже почти нулевой; просто добавить больше spatial tokens не гарантирует успех. Full27blocks эксперимент тоже не превзошёл best metric recipe, поэтому полное размораживание без контроля не является обоснованным лечением.

Известный defect legacy ConvNeXt augmentation/TTA повторно подтверждён CPU: белый background[1,1,1] превращается вcyan[0,1,1]. В текущем best SigLIP fine-tune `normal_flip=false`, inference `tta=false`, поэтому этот дефект **не объясняет его** score14.288070. Исправленный отдельный foreground flip уже существует и должен оцениваться как отдельная рецептура.

## Следующие действия

1. Проверить opt-in unfreeze attention pool при **том же** metric objective, seed, исходном fold1 head, первой эпохе и scheduler horizon3; сравнить с уже сохранённым metric epoch1. Не менять одновременно разрешение/augmentation/geometry. Это узкая проверка найденного bottleneck, а не обещание19.
2. Использовать уже идущий matched BCE/metric fold1 для проверки устойчивости objective, вместо продолжения40эпоховой головы: история указывает на overfitting.
3. Продолжить контролируемый early-layer normal-domain experiment, где original/adapted share224 resolution; рост reconstruction quality признавать полезным только при положительном downstream gate.
4. Для следующего существенного изменения сохранять train loss вместе с fixed train-probe AP и validation AP, без threshold tuning на probe. Это поможет отделить дальнейшее memorization от улучшения ранжирования. Данных текущего аудита недостаточно, чтобы оценить irreducible label noise или достижимость19.
