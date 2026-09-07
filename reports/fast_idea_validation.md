# Быстрый цикл проверки идей

## Что меняется в работе

Полное извлечение изображений и дообучение бэкбона больше не являются первым
тестом новой числовой фичи. Уже рассчитанные per-view embeddings переиспользуются.
Проверка идей выполняется на CPU, не конкурируя за GPU с текущими обучениями.

1. Сформулировать конкретную гипотезу, группу целевых дефектов и контрольный
   вариант. Для нового экстрактора сначала проверить конечность значений,
   инвариантности и несколько реальных объектов. Не менять разметку по выбросам.
2. Рассчитать новую фичу только для фиксированных screening IDs. При изменении
   экстрактора назначить новый cache-tag: старый кеш нельзя считать актуальным.
3. Провести matched ablation: одинаковые IDs, архитектура, seed, порядок батчей,
   фиксированное число эпох. Признаки выключаются маской, чтобы изменение
   размерности и случайной инициализации не подменяло их вклад.
4. Оценивать два seed, дельту к контролю, парный bootstrap и частоты классов.
   Пороги настраиваются на отдельной calibration-части; screening-метка не
   выбирает эпоху. Обучение нормализации/очистки — только train.
5. Сильный кандидат: положительная дельта на обоих seed и средний прирост
   порядка 0.15+; затем расширенная проверка на полном обучающем фолде.
   Это бюджетный фильтр, не тест статистической значимости. Малые/неустойчивые
   дельты не оправдывают немедленного дорогостоящего GPU-прогона. Целевые идеи
   для редких классов отправлять на расширенную выборку, а не отвергать по
   нескольким положительным примерам.
6. Только прошедшие расширенный контроль идеи переносить в end-to-end обучение.
   Замороженный encoder не полностью предсказывает эффект fine-tuning:
   новые архитектуры/аугментации проверять отдельным коротким GPU-пилотом.
   Итоговая цель >16 проверяется на полном протоколе, не на screening-оценке.

## Реализованный протокол v1

`scripts/screen_feature_ideas.py` использует fold 2 для train, fold 1 для
непересекающихся calibration/screen; fold 0 исключён. Итеративная multilabel
стратификация seed 2026 приблизительно сохраняет размеры и частоты меток.
Фактические размеры: train 1553, calibration 500, screen 1021. Все IDs и
числа положительных примеров сохранены в `feature_screen_v1/manifest.json`.
Для intersection/scale: только 6 положительных в calibration и 13 в screen.

Исторический отбор признаков уже использовал fold 1, а fold 0 ранее служил
для других экспериментов. Это development screening, не независимый новый
holdout. Повторное использование screening для поиска идей также приводит
к selection bias. Не выдавать его результат за подтверждённую локальную метрику.

Команда (нужен новый каталог для каждого запуска):

```bash
.venv/bin/python scripts/screen_feature_ideas.py --output reports/feature_screen_v2
```

Экстракция только выбранных объектов (после изменения кода фичей — новый tag):

```bash
.venv/bin/python scripts/build_stat_features.py \
  --screen-manifest reports/feature_screen_v1/manifest.json \
  --cache-tag stat_v2 --workers 4
```

Screening-таблица получает суффикс `_screen`, полные train/test таблицы не
перезаписываются. Маршрут проверен smoke-запуском на двух реальных IDs.

## Первый измеренный цикл

Frozen DINOv2-B336, attention head, BCE, 8 фиксированных эпох, CPU.
Четыре варианта, два seed; результаты относятся только к этому протоколу.

| Числовые признаки | seed 42 | seed 43 |
|---|---:|---:|
| Нет (только изображения) | 12.7466 | 12.9228 |
| Базовые | 13.2196 | 13.1484 |
| Ранее отобранные | 13.3556 | 13.1903 |
| Все | 13.3447 | 13.2397 |

8 опытов заняли 50.42 секунды целиком; каждый train+calibration+inference
4.06–5.99 секунды. Это время НЕ включает первоначальное извлечение embeddings
и числовых фичей. Ускорение достигается их повторным использованием и меньшим
объёмом обучения, а не равноценной заменой полного end-to-end эксперимента.

Решение: сохранить отобранный набор. Прирост полного набора относительно него
-0.0108/+0.0494 по seed слишком мал для немедленного полного запуска.
Приоритет следующего поиска — адресные группы признаков, а не добавление всех
дескрипторов сразу. Подробные метрики/интервалы: `feature_screen_v1/results.json`.

## Групповой screen: 12 опытов за 61.39 секунды

Запуск: `scripts/screen_feature_ideas.py --campaign groups --output reports/feature_screen_groups_v1`.
Контроль — базовые числовые признаки; добавляется ровно одна группа.
Остальной протокол и объекты совпадают с v1.

| Добавленная группа | Дельта seed 42 | Дельта seed 43 |
|---|---:|---:|
| Треугольники | -0.3181 | -0.0401 |
| Рендерные статистики | -0.2178 | -0.1319 |
| Топология | +0.0341 | -0.0621 |
| Локальная поверхность | +0.0789 | +0.1499 |
| Отношения признаков | -0.2181 | +0.0001 |

Локальная поверхность — единственная группа с положительным эффектом на обоих
seed, но средний прирост всего 0.1144: это кандидат для следующего дешёвого
теста поверх отобранного набора, не основание сразу дообучать backbone.
Отрицательные результаты не доказывают бесполезность фичей для других моделей
или в комбинации: ранее отобранная комбинация уже показывала пользу.
Ни одна группа пока не прошла установленный ориентир 0.15+ на этом screen.
46 тестов проходят, включая проверку состава групповых абляций.

## Локальные признаки поверх отобранных

`--campaign local_increment` сравнивает отобранные 408 признаков с добавлением
336 локальных (744 активных), сохраняя архитектуру и остальные условия.
Дельты по seed 42/43: +0.2563/+0.0200. Дополнительные seed 44/45:
+0.1334/+0.0959. Все четыре положительны, среднее +0.1264, но каждый парный
95% bootstrap-интервал включает ноль. Дополнительные seed не являются новой
независимой выборкой: они проверяют только чувствительность к обучению.

Решение: слабый, но последовательный кандидат на расширенный CPU-контроль;
пока не менять состав признаков дорогих end-to-end запусков. Номинальный
ориентир +0.15 не достигнут, однако одинаковый знак на четырёх seed оправдывает
дешёвое расширение выборки. Результаты находятся в
`feature_screen_local_increment/results.json` и
`feature_screen_local_increment_confirm/results.json`. 47 тестов проходят.

## Расширенный контроль

`--expanded` использует весь fold 2 для обучения и весь fold 1 за исключением
прежних calibration IDs для оценки. Calibration IDs не меняются; fold 0
по-прежнему исключён. Проверки вложенности и непересечения довели suite до
48 проходящих тестов. Это расширение development-выборки, не новый holdout.

Локальные признаки поверх selected: +0.08074/+0.24653 по seed 42/43,
среднее +0.16364. Парные 95% интервалы [-0.10908, 0.23668] и
[0.01958, 0.45811]. Источник: `feature_screen_local_expanded/results.json`.
Предварительный отбор пройден: запущена штатная frozen DINOv2-B336 BCE модель
на полном fold-0 протоколе, 40 эпох, seed 42, CPU, `--include-local`.
Каталог `models_dinov2_local_bce`; лог `reports/dinov2_local_bce.log`.
Сравнивать с `models_dinov2_stat_bce` после завершения, не объявлять
screening-дельту итоговым приростом. Дорогие live fine-tuning запуски не менялись.

## Полный fold-0 результат: локальные признаки не продвигаются

`models_dinov2_local_bce` завершил 40 эпох. Перекрёстно калиброванная оценка
13.734533 против 13.717273 у frozen DINOv2 BCE без добавления local:
дельта +0.017259, парный 95% интервал [-0.241983, 0.267138].
Quality F1 0.693194, weighted defects F1 0.680260.
Источник: `reports/dinov2_local_comparison.json`.

Прирост на подвыборке не перенёсся убедительно на штатный протокол.
Локальную группу не добавлять в дорогие fine-tuning запуски на этом основании.
Это сравнение практических моделей, а не строгая изолированная оценка фичи:
штатные heads имеют разную входную размерность, исходный обучался на GPU,
новый на CPU. Малую дельту нельзя интерпретировать как причинный эффект фичей.
Быстрый screen выполнил роль отбора гипотез, а полный контроль предотвратил
необоснованное продвижение. Цель >16 остаётся недостигнутой.

## Гипотеза усиления регуляризации

Из-за раннего пика качества frozen heads проверен dropout 0.6 вместо 0.35:
тот же selected-набор, 8 эпох, исходная малая выборка, seed 42/43.
Оценки 12.89031/13.00650 против 13.35556/13.19033 у контроля:
дельты -0.46525/-0.18383. Гипотеза отвергнута для этого фиксированного
бюджета; полный запуск не нужен. Это не исключает другой оптимальный срок
обучения с большим dropout. Результаты: `feature_screen_dropout06/results.json`.
CLI `--variants selected --dropout .6` позволяет не повторять остальные
фичевые абляции; параметры фиксируются в manifest.

## Позиции шести видов

Проверена гипотеза, что permutation-invariant head теряет полезную информацию
о верхнем/нижнем/боковых ракурсах. Опциональные шесть обучаемых позиционных
векторов стартуют с нуля: начальный прогноз точно совпадает с контролем,
градиенты проверены тестом; старые checkpoints/default поведение не меняются.
`--variants selected --view-positions`: score 13.356630/13.144559 по seed 42/43
против 13.355561/13.190331. Дельты +0.001069/-0.045771: улучшения в этом
8-epoch screen нет, полный запуск не назначается. 49 тестов проходят.
Источник: `feature_screen_positions/results.json`.

## BCE без повышенного веса положительных меток

`--variants selected --positive-weight none` на той же малой выборке:
13.578689/13.255635 по seed 42/43, против контроля 13.355561/13.190331.
Дельты +0.223128/+0.065305, среднее +0.144217. Это кандидат для дешёвого
расширенного сравнения, не доказательство общего выигрыша и не причина
менять loss уже запущенных fine-tuning моделей. Пороги по-прежнему
настраиваются только на calibration. Результаты:
`feature_screen_unweighted/results.json`.

Расширенная проверка BCE без pos-weight завершена:
13.053797/13.247641 против 13.220605/13.130486 у контроля.
Дельты -0.166807/+0.117156; эффект сменил знак между seed, среднего выигрыша
нет. Совпадение всех train/calibration/screen IDs и частот меток в manifest
проверено. Гипотеза не проходит расширенный отбор; полный запуск не назначать.
Источник: `feature_screen_unweighted_expanded/results.json`.

## Состав визуального дескриптора

На DINOv2 сохранён полный размер head, но одна половина входного дескриптора
замаскирована нулями. `--descriptor pooled` оставляет CLS, `patch` — среднее
по патчам. Исходный кеш не меняется, 50 тестов проходят.
CLS-only: 13.107401/13.189355; patch-only: 13.227021/13.202993;
обе части (контроль): 13.355561/13.190331. Ни одно исключение половины
не даёт положительного эффекта на обоих seed. Сохранять обе части.
Это оценка маскированного входа фиксированной архитектуры, не всех возможных
классификаторов на CLS или патчах. Результаты: `feature_screen_cls/results.json`,
`feature_screen_patch/results.json`. Новое извлечение бэкбона не потребовалось.

## Квантильная нормализация геометрии

`--geometry-normalization quantile`: 128 обученных только на train квантилей,
нормальное выходное распределение; пропуски заполнены train-медианами.
Результат selected-набора: 13.376403/13.160743 против 13.355561/13.190331.
Дельты +0.020843/-0.029588: устойчивого прироста нет, полную модель не менять.
Источник: `feature_screen_quantile/results.json`.

## Параллельная идея из исследований: kNN

Первоисточник: https://github.com/facebookresearch/dinov2/blob/main/dinov2/eval/knn.py
— косинусные соседи и температурное голосование. Адаптация в
`scripts/screen_knn.py`: среднее шести нормализованных CLS/pooled векторов,
k=20, T=0.07, голосование по multilabel train-меткам. Только train IDs
формируют базу соседей; calibration подбирает пороги. Это одна модель, не бленд.

Параллельные CPU-прогоны на фиксированном screen:
DINOv2 11.131943, SigLIP2 12.097024. Оба хуже обучаемого head;
полный прогон этой конкретной конфигурации не назначается. Результаты:
`knn_dino_screen/results.json`, `knn_siglip_screen/results.json`.
53 теста проходят, включая точный соседский прогноз и диапазон вероятностей.

Другие активные ветки на момент проверки: fine-tuning SigLIP2 и crop-only
экстракция DINOv2 на 3074 screening объектах. Групповые CPU-тесты SigLIP2
завершились в `siglip2_screen_groups`; отдельная Colab-сессия
`mesh-ideas-parallel` создана для следующей независимой ветки.

## Crop и параллельная Colab-ветка

Crop DINOv2 на тех же 3074 IDs: 13.331142/13.258390 против
13.355561/13.190331 у full-frame. Дельты -0.024419/+0.068059:
нет устойчивого выигрыша, полная экстракция не назначается.
Источник: `feature_screen_crop/results.json`. Исходные PNG не менялись.

Групповой screen SigLIP2 завершён: render +0.1041/+0.0622 к base,
tri -0.1454/-0.1336, topology -0.0435/-0.0444, local -0.2738/+0.0914,
ratio +0.0184/-0.3538. Ни одна группа не даёт крупного устойчивого прироста.
Источник: `siglip2_screen_groups/results.json`.

В Colab подтверждён Tesla T4 15360 MiB, сессия `mesh-ideas-parallel`.
Независимый эксперимент: контрольный attention head против одного блока
cross-view Transformer, SigLIP2 embeddings + selected geometry, два seed,
8 эпох, те же train/calibration/screen IDs. Экспорт train-only нормализации
в `outputs/colab_context_screen`; raw PNG/NPZ не передаются. Крупная загрузка
получила HTTP 400, поэтому пакет передан 20 частями по 4 MiB с SHA-256 проверкой.
Обучение запущено через `scripts/colab_start_context.py`, статус/лог читаются
`scripts/colab_check_context.py`. Не объявлять гипотезу успешной до результатов.
54 локальных теста прошли, включая градиенты cross-view attention.

## Результат cross-view и следующая гипотеза

Colab cross-view завершён (`colab_context_results.json`): контроль
13.782449/13.760507, Transformer 13.537192/13.726442 на seed 42/43.
Дельты -0.245257/-0.034066: гипотеза отклонена, полный прогон не назначается.

Следующая проверка: BCE против BCE + 0.5 soft-F1, те же данные, два seed,
8 эпох, фиксированная calibration/screen выборка. Мотивация —
[sigmoidF1](https://arxiv.org/abs/2108.10566), но реализация здесь является
собственным простым batchwise soft-F1, не точным воспроизведением статьи.
Веса quality=0.5, дефекты делят оставшиеся 0.5 по support обучающей части.
Новые данные и тяжёлая экстракция не нужны; используется существующий T4.
Запуск: `scripts/colab_start_f1.py`; результат: `f1_results.json` на Colab.
55 локальных тестов проходят, включая конечность градиентов soft-F1.

Soft-F1 завершён: 13.589040/13.623981 против 13.782449/13.760507,
дельты -0.193410/-0.136527. Отклонён. Локальный артефакт:
`colab_f1_results.json`.

Следующая независимая гипотеза — feature-space mixup (alpha=0.2), мотивирована
[mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412).
Одна перестановка объектов и один коэффициент применяются к шести видам,
геометрии и multilabel targets; смешиваются только train-строки.
Это адаптация к frozen features, не воспроизведение image-space экспериментов статьи.
Два seed, 8 фиксированных эпох, calibration и screen не смешиваются.
DINO CPU: `dino_screen_mixup`, контроль `feature_screen_v1` selected.
SigLIP T4: `scripts/colab_start_mixup.py`, контроль обучается в том же запуске.

DINO mixup завершён: 13.456168/13.031577 против 13.355561/13.190331,
дельты +0.100607/-0.158754. Нет устойчивого выигрыша, полный прогон DINO
с этой настройкой не назначается. 56 локальных тестов проходят.

SigLIP mixup на T4 также завершён: 13.490879/13.723811, дельты к
своему контролю -0.291571/-0.036697. Отклонён на обоих seed.
Артефакт: `colab_mixup_results.json`. Оба mixup процесса терминальны;
результаты не являются оценкой новой модели на полном fold 0.

## Геометрия без LayerNorm и DINOv3

Проверена гипотеза, что LayerNorm по признакам объекта теряет полезный масштаб
после train-only стандартизации. Инициализация прочих слоёв сохранена,
замена на Identity сделана после создания модели, остальные настройки прежние.
DINO: 13.398267/13.358396 против 13.355561/13.190331,
дельты +0.042707/+0.168065; назначена расширенная проверка
`dino_expanded_geonorm` с неизменной calibration частью.
SigLIP T4: 13.621915/13.483230 против 13.782449/13.760507,
дельты -0.160534/-0.277277, гипотеза для этого backbone отклонена.
Артефакт Colab: `colab_geonorm_results.json`.

Новый backbone-кандидат: [DINOv3 ViT-L/16](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m),
303M параметров, pretrained LVD-1689M, размер 256. timm 1.0.29 поддерживает
модель без обновления окружения. Перед screening — smoke на двух реальных
объектах, затем только 3074 ранее зафиксированных IDs; не полная экстракция.
Дескриптор CLS + mean patch tokens исключает все prefix/register токены.
Наличие более сильных результатов в model card не доказывает выигрыш на мешах.

Расширенная DINO-проверка без LayerNorm: 13.347188/13.162003 против
13.220605/13.130486, дельты +0.126583/+0.031517. Назначена полная
fold-0 проверка двух CPU моделей с одинаковым seed/40 эпохами:
`models_dinov2_geonorm_bce` и `models_dinov2_geonorm_control`.
Сравнивать их cross-calibrated прогнозы; screen gain не считать итоговым.
Флаг абляции сохраняется в checkpoint и учитывается при fine-tuning.

DINOv3 smoke успешно извлёк конечные дескрипторы двух объектов размерности
2 x 6 x 2048. Запущена экстракция `data/dinov3_l256_screen`, лог
`reports/dinov3_screen_extract.log`. Пока это не результат качества.
57 локальных тестов проходят (до добавления флага в full trainer).

DINOv3 extraction завершена: 3074 x 6 x 2048. Запущен
`dinov3_screen_v1` (images_only и selected, seed 42/43), точно прежние IDs,
fold 0 исключён. Полные CPU прогоны geonorm и контроля завершили 40 эпох;
итоговое сравнение в `dino_geonorm_full_comparison.json`.

Colab: отдельная проверка ASL против BCE, seed 42/43, 8 эпох.
Мотивация и формула: [официальный код Alibaba-MIIL/ASL](https://github.com/Alibaba-MIIL/ASL/blob/main/src/loss_functions/losses.py).
Настройки gamma_negative=4, gamma_positive=1, negative clip=0.05,
detached focusing, без дополнительного pos_weight. В отличие от исходного
кода используется mean reduction для масштаба, сопоставимого с текущим BCE.
Сохранение no_grad контекста и сведение к BCE при нулевых gamma/clip
проверены тестами. Всего 59 тестов проходят.

ASL завершён: 13.558456/13.712411 против 13.782449/13.760507,
дельты -0.223993/-0.048097. Полное обучение этой настройки не назначается.
Артефакт `colab_asl_results.json`.

Полный fold 0, geonorm: cross-calibrated 13.833645 против CPU контроля
13.758287, +0.075357, paired bootstrap 95% [-0.130049, 0.292449].
Не убедительное улучшение и ниже текущего SigLIP fine-tuned 14.163815;
дорогое fine-tuning этой геометрической абляции пока не назначается.

DINOv3 256 selected: 13.287190/13.016412 против DINOv2 selected
13.355561/13.190331. Images-only DINOv3: 12.993212/12.835982.
Замена backbone при 256 не прошла screening. Следующая ограниченная проверка:
384 px на тех же 3074 IDs, гипотеза о сохранении мелких поверхностных дефектов.
Экстракция `data/dinov3_l384_screen`, лог `dinov3_384_screen_extract.log`.
Это не доказательство недостаточности разрешения и не полный прогон датасета.

## Пропускная способность head и скорость обучения

Пока DINOv3 384 извлекается, Colab проверяет SigLIP head width 512 против 256
(два seed, прежние данные/8 эпох). Размеры слоёв меняются, поэтому одинаковый
seed не означает идентичную инициализацию весов; сравниваем две конфигурации.
Запуск `colab_start_width.py`, артефакт `colab_width_results.json`.

Независимый CPU screen: SigLIP selected с LR 1e-4 против 5e-4, по два seed,
фиксированные 8 эпох. Мотивация — ранние пики full-validation и последующее
снижение при падении train loss. Это проверка режима обучения, не новая фича.
Контроль запускается локально заново с той же архитектурой и маской геометрии;
нельзя подставлять Colab контроль с другим размером geometry input.
Артефакты `siglip_screen_slower_lr` и `siglip_screen_lr_control`.

Width 512 завершён: 13.634244/13.765873 против 13.782449/13.760507,
дельты -0.148205/+0.005366. Расширение head не продвигается.
LR 1e-4 за 8 эпох: 12.581368/12.798711; уже seed 42 сильно хуже
контроля 5e-4 (13.625639). Этот короткий режим не продвигается;
вывод не распространяется на более длительное обучение с тем же LR.

Контроль LR завершён и на seed 43: 13.546130. Итоговые дельты
LR 1e-4 против 5e-4: -1.044271/-0.747419. Оба процесса терминальны.
59 тестов проходят после изменения CLI learning-rate.

## Порядок шести ракурсов

Новый Colab screen: общая per-view projection, затем конкатенация всех шести
векторов в фиксированном порядке и geometry embedding вместо invariant
attention/mean/max/std. Гипотеза — различение информации в фиксированных
ракурсах для partial/open/scale. Это отдельная модель, не blend.
Контроль прежний SigLIP attention; меняются и структура, и число параметров,
поэтому это сравнение архитектур, а не чистый причинный тест одного фактора.
Два seed, 8 эпох; `colab_start_ordered.py`, `colab_check_ordered.py`.
Тест проверяет зависимость от перестановки, градиенты обоих входов и шесть видов.

DINOv3 384 extraction завершена (3074 объектов), запущен
`dinov3_384_screen_v1`: images_only и selected, два seed, прежний manifest.

Ordered head на Colab: 13.546025/13.654308 против 13.782449/13.760507,
дельты -0.236425/-0.106200. Эта архитектура не продвигается.
Артефакт `colab_ordered_results.json`. 60 локальных тестов проходят.

DINOv3 384 selected: 13.471348/13.631834 против DINOv2 336
13.355561/13.190331, дельты +0.115788/+0.441503.
Images-only: 13.266800/12.784386. Сравнение меняет backbone и разрешение;
положительный результат относится к конфигурации в целом.
Назначен полный кэш `data/dinov3_l384` для fold-0 проверки; параллельно
добавлены seed 44/45 для DINOv3 и DINOv2 контроля. На этом этапе
не заявлять метрику нового backbone на полном fold 0 или достижение 16.

Дополнительные seed завершены: DINOv3 13.258606/13.307858 против
DINOv2 13.177087/13.044018. Дельты +0.081519/+0.263840.
Таким образом, положительный screening прирост на всех четырёх seed,
средняя дельта около +0.226. Полная экстракция остаётся обоснованной,
но повторное использование screen не заменяет последующую fold-0 оценку.

## Группы признаков и техническая готовность DINOv3 fine-tuning

`dinov3_384_groups` завершил 12 прогонов: base плюс отдельно tri/render/
topology/local/ratio, два seed, та же train/calibration/screen выборка.
Группы ещё не выбраны для full training: сверять paired дельты в results.json.

Fine-tuner теперь разрешает `vit_large_patch16_dinov3.lvd1689m` и по-прежнему
проверяет точное совпадение backbone с кэшем исходной головы.
Добавлен тест исключения четырёх register tokens вместе с CLS из mean patches.
Реальный synthetic optimizer smoke DINOv3 384 с последними четырьмя блоками
завершён: выход [1,11], 5 prefix tokens, конечные градиенты, обновление параметра
1.04904e-5, peak allocated GPU 2,103,533,568 bytes. Ранние блоки остаются frozen.
Артефакт `dinov3_training_smoke.json`; это проверка работоспособности,
не обучение на размеченных объектах и не метрика качества. 61 тест проходит.

Итоговые групповые дельты seed 42/43: tri +0.0981/-0.2584,
render +0.3357/-0.2172, topology -0.1354/-0.2710,
local +0.2001/-0.3243, ratio -0.0767/-0.2678.
Ни одна группа отдельно не проходит двух-seed screening; оставляем прежний
selected для основной полной проверки DINOv3, без новых расширений признаков.

## Длительный режим и приоритет ошибок

Colab проверяет SigLIP LR 1e-4, 40 эпох против прежних LR 5e-4, 8 эпох,
два seed, fixed-final-epoch. Это сравнение двух режимов, а не чистая абляция LR;
выбор эпох не использует screen метки. `colab_slowlong_results.json`.

Диагностика `scripts/audit_error_priorities.py` на выбранном SigLIP fold 0:
quality F1=0.718, FP=184, FN=98 (good support=457).
Идеальная замена только quality дала бы +2.82; это недостижимая oracle-оценка
резерва, не результат модели. Среди дефектов крупнейший oracle-резерв у
simple (+0.507), lowpoly (+0.435), noisy (+0.416), open (+0.386).
Вывод для следующего поиска: приоритет quality и частым дефектам;
одна только работа над редкими intersection/scale не решит отставание до 16.
Артефакт `error_priorities_siglip.json`; исходные прогнозы/метки не менялись.

Длительный режим завершён: 13.746653/13.306317 против
13.782449/13.760507, дельты -0.035797/-0.454190. Отклонён.
После диагностики и изменения Colab-режима 61 тест проходит.

## Усиление quality в BCE

Новая проверка после диагностики: quality получает 0.5 суммарного веса,
дефекты делят 0.5 по train support, sqrt pos_weight сохраняется.
Это та же функция metric_label_weights, ранее не давшая выигрыша DINOv2;
здесь отдельно проверяется перенос на DINOv3 и SigLIP.
DINOv3 384: 13.675171/13.402169 против 13.471348/13.631834,
дельты +0.203823/-0.229666. Нет устойчивого выигрыша; основной full-fold
прогон остаётся с обычным BCE. Артефакт `dinov3_384_metric_screen`.
SigLIP — независимое сравнение на T4, `colab_qualityweight_results.json`.
61 тест проходит; default screening loss сохраняет обычный mean reduction.

SigLIP quality-weight завершён: 13.303641/13.472974 против
13.782449/13.760507, дельты -0.478809/-0.287533. Отклонён.
В этой конфигурации даже quality F1 снизился на обоих seed: увеличение
веса задачи само по себе не гарантирует улучшения её валидационной метрики.

## Раздельные обучаемые ветки качества и дефектов

Colab `separate`: один frozen SigLIP encoder, две независимые обучаемые ветки
для непересекающихся выходов (10 дефектов и quality). Вероятности одной метки
не усредняются; это multi-head архитектура, а не blend готовых прогнозов.
Контроль — прежняя общая attention head. Число параметров увеличивается,
поэтому результат нельзя объяснять только устранением конфликта градиентов.
Обычный BCE и pos_weight сохранены; два seed, 8 эпох, те же разбиения.
Тест проверяет отсутствие ненулевого градиента в defect ветке при backward
только quality выхода. Запуск `colab_start_separate.py`.

## Полная проверка DINOv3 стартовала

Train-cache DINOv3 384 завершён: 8964 объекта. Не дожидаясь test-cache,
запущена CPU голова `models_dinov3_bce` (обычный BCE, 40 эпох, seed 42,
train folds 1+2, validation fold 0). Лог `dinov3_full_head.log`.
Это пока запуск, не полный результат. Test extraction продолжает свой процесс.

Добавлена парная bootstrap-проверка четырёх screening seed:
`scripts/compare_dinov3_screen.py`, `dinov3_screen_comparison.json`.
Усредняются разницы метрик отдельных моделей, не вероятности; одни и те же
bootstrap индексы используются для всех seed. Интервал условный на fitted
моделях/порогах и не учитывает selection bias от многократного screen.
Чтение результата Colab separate задержалось на клиентском вызове;
запуск обучения не дублирован и не объявлен упавшим из-за задержки наблюдения.

Bootstrap: mean screening delta +0.225663, условный paired-row 95% интервал
[-0.081125, 0.562787]. Даже четыре положительных seed не доказывают
статистически уверенное улучшение: ошибки на общих объектах коррелированы.
Полная fold-0 оценка остаётся необходимой.

## Завершение frozen DINOv3 и восстановление результата Colab

DINOv3 head завершила 40 эпох. Выбрана эпоха 4: same-fold tuned 14.009977,
cross-calibrated 13.819197. Против fine-tuned SigLIP 14.163815:
delta -0.344618, paired bootstrap 95% [-0.588411, -0.063906].
Это сравнение разных стадий обучения, не изолированный backbone эффект.
Артефакт `dinov3_frozen_vs_siglip.json`. Отдельно сравнивается с CPU frozen
DINOv2 в `dinov3_frozen_vs_dinov2.json`.

Colab separate результат восстановлен прямым download, без exec:
12.804935/13.057530 против 13.782449/13.760507. Обе дельты отрицательны,
архитектура отклонена. `colab_separate_recovered.json`, remote log содержит
FINISHED. Завершён только зависший локальный клиент чтения PID 279441;
Colab kernel и обучение не перезапускались. В CLI начальный execute_code
для chdir выполняется до основного вызова с пользовательским timeout.

DINOv3 fine-tuning: условная цепочка smoke на 8 реальных батчах с исходной
головой -> при успехе 3 эпохи, последние 4 блока + head, прежний fold 0.
Логи `dinov3_finetune_smoke.log` и `dinov3_finetune_train.log`.
Нельзя считать условный запуск состоявшимся до smoke/появления train процесса.

Сопоставимый CPU frozen контроль DINOv2: 13.758287; DINOv3 13.819197,
delta +0.060910, paired bootstrap 95% [-0.193374, 0.374245].
Большая часть screening выигрыша на full fold не подтвердилась;
дообучение рассматривается как следующая отдельная гипотеза, не гарантированный рост.

Реальный smoke завершён: 8/8 батчей, backbone update 1.144409e-5,
peak GPU 2,295,519,232 bytes. Полное трёхэпоховое дообучение действительно
запущено (PID 280825), output `models_dinov3_finetune`, trainable 51,437,009.

## Регуляризованная линейная альтернатива

Параллельно DINOv3 fine-tuning запущены CPU probes
`dinov3_pca_logistic` и `siglip_pca_logistic` через
`scripts/screen_pca_logistic.py`: mean/max/std по видам, train-only
стандартизация -> train-only PCA 128 -> train-only стандартизация PCA,
selected geometry с train-only очисткой/импутацией/стандартизацией,
11 logistic outputs с C=0.01/0.1/1. Пороги только на calibration;
выбор C по reused screen — не независимая оценка. Никаких прогнозов
нейросети на входе и никакого блендинга. Прогнозы сохраняются для аудита.

Оба PCA-logistic прогона завершены. DINOv3 C=0.01/0.1/1:
12.627894/12.444457/11.706544. SigLIP:
12.847017/12.471849/11.824278. Все существенно ниже attention screen;
полное обучение этой PCA-128 конфигурации не назначается.
Сходимость достигнута максимум за 118 итераций из 1000, так что это
не остановка solver по лимиту. Не распространять вывод на все линейные модели.

## Нелинейный контроль PCA-признаков

RBF kernel ridge на той же train-only PCA-128 + selected geometry,
gamma=1/input_dimension, alpha=0.1/1/10. Все 11 выходов обучаются совместно
решением kernel ridge; scores clipped [0,1] не являются калиброванными
вероятностями. Пороги отдельно на calibration.
DINOv3: 12.636331/12.805414/11.463402. SigLIP:
12.967050/12.747048/11.962200. Лучшие варианты чуть выше logistic,
но всё ещё существенно ниже attention head; полное обучение не назначается.
Артефакты `dinov3_kernel_ridge` и `siglip_kernel_ridge`.
В первых запусках prediction NPZ сохранились с историческим префиксом C;
results.json явно указывает alpha. Для последующих запусков префикс исправлен
на ridge_alpha, численная процедура не менялась.

## Прямые отношения между ракурсами

`src/view_relations.py`: 42 label-free признака из cached embeddings:
15 попарных cosine similarities + 6 log1p-норм для каждой из двух половин
дескриптора. Train-only стандартизация, clip [-10,10], добавление к geometry
ветке. Это признаки внешнего вида ракурсов, не геометрическое доказательство
пустоты/дефекта; соответствие целевым классам проверяется экспериментально.
Два seed на DINOv3 и SigLIP, прежние фиксированные части.
Контроль `--zero-view-relations` оставляет те же 42 входа, зануляя значения:
одинаковые размеры слоёв и инициализация. Сравнивать именно с этим контролем,
а не только со старой head другой размерности. Артефакты
`dinov3_view_relations{,_control}` и `siglip_view_relations{,_control}`.
В первых candidate logs active_features=408 относится только к старой геометрии;
фактически добавлены ещё 42 relation признака. Новые logs имеют relation_columns.

Все 8 прогонов завершены. DINOv3 candidate 13.255594/13.361506,
matched control 13.298397/13.415749: -0.042803/-0.054243.
SigLIP candidate 13.647337/13.478850, matched control 13.624986/13.444315:
+0.022352/+0.034535. У SigLIP слабый положительный сигнал, но новая
конфигурация не превосходит старый selected на обоих seed (старый
13.625639/13.546130); крупного выигрыша нет, дорогое full training не назначается.
Фича доступна как опция для дальнейших проверок, default модели не изменён.
64 теста проходят, включая cosine-инвариантность к масштабу и нулевые векторы.

## Признаки нескольких последних блоков

Мотивация: [официальный linear evaluation DINOv2](https://github.com/facebookresearch/dinov2/blob/main/dinov2/eval/linear.py)
конкатенирует CLS нескольких последних блоков и опционально final patch mean.
Наша адаптация для DINOv3: CLS всех четырёх последних блоков, затем patch means
всех четырёх блоков, norm=True, без register tokens. Это не точное повторение
официального протокола. Размер per-view дескриптора 8192 вместо 2048.
Экстрактор получил --last-blocks; default=1 сохраняет старый вычислительный путь.
Перед screening назначен smoke на двух реальных объектах. Fine-tuner явно
отклоняет multi-layer cache до отдельной поддержки, чтобы не смешать схемы входа.

Первый реальный smoke обнаружил, что timm DINOv3 реализован классом Eva,
без get_intermediate_layers. Исправлено на поддерживаемый forward_intermediates
(indices=4, output_fmt=NLC, return_prefix_tokens=True, norm=True).
Неуспешный smoke cache сохранён как неполный, в обучение не допускается.
Повторный smoke использует новый каталог `dinov3_multilayer_smoke_v2`.

Повторный smoke завершён: shape (2,6,8192), все значения конечны.
Срез последнего слоя сопоставлен с исходным кэшем по item_id:
max abs difference 0.0043945, проверка atol=rtol=0.01 проходит.
Пути извлечения и batch sizes различаются; побитовая идентичность не заявляется.
65 тестов проходят. Запущено извлечение `dinov3_multilayer_screen` только
на 3074 screening IDs, параллельно текущему fine-tuning; не полный кэш.

Для последующей проверки multi-layer добавлен `--last-layer-only`:
ранние CLS/patch chunks зануляются, последний CLS и patch mean сохраняются
в исходных позициях. Размер head, инициализация и число параметров совпадают
с multi-layer кандидатом. Это основной контроль вклада дополнительных слоёв;
отдельно остаётся сравнение с прежним компактным 2048-входом.
Тест проверяет расположение ненулевых chunks, отсутствие изменения исходного
массива и отклонение single-layer cache. Всего 66 тестов проходят.

## Отдельные части DINOv3 дескриптора

Пока GPU выполняют fine-tuning и multi-layer extraction, CPU проверил
CLS-only и patch-mean-only на DINOv3 384, с занулением исключаемой половины
для сохранения архитектуры. CLS-only: 13.329589/13.209519;
patch-only: 13.149886/12.823950. Исходный joint: 13.471348/13.631834.
Оба варианта хуже joint на обоих seed; оставляем CLS + patch mean.
Артефакты `dinov3_descriptor_cls` и `dinov3_descriptor_patches`.
Это вклад частей дескриптора в данной конфигурации, не универсальный
вывод о значимости CLS или patch tokens для всех задач.

## User license requirement supersedes pending DINOv3 work

On 2026-09-06 the user explicitly required an open license for pretrained
feature methods. Audit: `pretrained_licenses.md`. DINOv3 uses custom restrictive
terms, unlike Apache-2.0 DINOv2 and current SigLIP2 weights. Interrupted only
our DINOv3 fine-tuning PID 280825 and multi-layer extraction PID 283398;
both confirmed terminal, all saved files retained. Neither unfinished run is
a completed evaluation. Do not resume/promote these assets under the current
permissive-license requirement. New candidate is DINOv2-L/14 reg4 at 336,
smoke completed, screening extraction running. Main goal >16 is still unmet.

## Open-license continuation: SigLIP smoothing

While DINOv2-L reg4 extraction runs, launched Colab SigLIP2 label smoothing:
train targets 0/1 -> 0.025/0.975 (epsilon=0.05), original train supports for
pos_weight, unchanged hard calibration/screen targets. Two seeds, 8 epochs,
paired BCE control. `colab_start_smoothing.py`, PID 14958 confirmed at launch.
Download result/log directly; an observation delay is not evidence of failure.
Open-weight policy now also checked in feature screen, PCA/logistic/kernel
screen and kNN entry points, not only full extraction/training. 67 tests pass.

DINOv2-L reg4 train screening cache completed: 3074 objects. Started
`dinov2_lreg336_screen_v1`: images_only and selected, seeds 42/43,
same original manifest. Colab downloads timed out without output on first
attempt; the bounded direct retry recovered `colab_smoothing_results.json`.
No duplicate smoothing training was started. Future bounded shell calls use
pipefail so timeout exit codes are not hidden by output redaction pipes.

Smoothing final: 13.648414/13.693062 vs 13.782449/13.760507,
deltas -0.134036/-0.067445. Rejected.
DINOv2-L reg4 336 selected: 13.337997/13.285052 vs original DINOv2-B
13.355561/13.190331. Not consistent improvement. Image-only:
12.078669/12.190280. Do not promote the 336 configuration to full training.
Next bounded test uses model-card native 518 resolution, same 3074 IDs:
`data/dinov2_lreg518_screen`, log `dinov2_lreg518_extract.log`.
License stays the exact approved Apache-2.0 checkpoint; no new weights.

## Open pretrained features + CatBoost screening

Completed independent CPU probes alongside the DINOv2-L 518 extraction.
Fixed 1553 training / 500 calibration / 1021 screen objects; preprocessing
fits training only. Concatenate mean/max/std view descriptors, train-only
PCA-128 and 408 selected geometry features. CatBoost MultiLogloss, 400 trees,
learning rate 0.05, depths 4 and 6, seed 42, four CPU threads, no validation
early stopping. Thresholds use calibration only. No ensemble.

| Pretrained cache | Depth 4 | Depth 6 |
|---|---:|---:|
| DINOv2-L reg4 336 | 12.803607 | 12.840967 |
| SigLIP2 SO400M 384 | 13.066687 | 12.925437 |

Artifacts: `dinolreg_pca_catboost/results.json`,
`siglip_pca_catboost/results.json`. Both are below their existing neural-head
screens (DINOv2-L 13.337997/13.285052; local SigLIP 13.625639/13.546130).
Reject these PCA+CatBoost configurations for full training. This does not
establish that all boosting or pretrained-feature combinations are inferior.
The repeatedly used screening set is a development estimate, not a pristine
holdout; none of these scores meets the user's >16 objective.

## DINOv2-L intermediate-layer probe (open weights)

Research source: https://github.com/facebookresearch/dinov2/blob/main/dinov2/eval/linear.py
Upstream linear evaluation compares one/four final block CLS vectors and
optional final patch mean. Our adaptation retains CLS and patch means for
all four blocks; it is not an exact reproduction of upstream linear evaluation.
Use the already license-approved reg4 Large checkpoint at 336 px, fixed
3074 screening IDs, no labels in extraction. Smoke on two objects completed:
shape (2,6,8192), finite; final CLS/patch slices agree with the previous
single-layer cache within atol/rtol .01 (max absolute difference .0048828125,
different extraction batch sizes). Full screening extraction launched in
`data/dinov2_lreg336_multilayer_screen` alongside the finishing 518 single-layer
run. Compare selected geometry, seeds 42/43, eight epochs, against
`--last-layer-only` on the same cache to retain matched head dimensions.
Do not consume the cache until train_complete.json and aligned IDs exist.
No multilayer F1 result yet; no claim that the >16 goal is achieved.

518 extraction subsequently completed all 3074 rows, cache shape
(3074,6,2048). Launched `dinov2_lreg518_screen_v1` (images_only and selected,
seeds 42/43) on CPU while four-layer extraction uses GPU. The preceding turn
made progress by completing PCA/CatBoost probes and rejecting those specific
configurations; this continuation does not merely wait on the earlier job.

518 screen completed: images_only 12.829423/13.147991; selected
13.256482/13.491898. Versus matched L-reg4 336 selected, deltas
-0.081514/+0.206846. Mixed across seeds: do not promote to full training
based on this screen. Four-layer 336 extraction continues independently.

## Check unsupervised compression bottleneck

Previous continuation made progress: completed 518 screening and declined
full training due mixed seed deltas, started verified four-layer extraction.
While it runs, test pooled mean/max/std features without PCA using the same
regularized logistic outputs, selected geometry and fixed screening split.
Hypothesis: unsupervised PCA-128 can discard low-variance discriminative
directions. No claim that this explains the earlier weak classifier scores.
`screen_pca_logistic.py --pca-components 0` retains all standardized image
dimensions. Scaling still fits training only. C values unchanged .01/.1/1.
Launches: `siglip_no_pca_logistic`, `dinolreg518_no_pca_logistic`, and matched
`dinolreg518_pca_logistic_control` (PCA128). Existing SigLIP PCA128 is the
other control. No validation examples enter any representation fit. Two new
tests verify training-transform independence of held-out values and reject
invalid input; 69 tests pass. These are development screens, not final scores.

No-PCA logistic results at C=.01/.1/1: SigLIP 12.911335/12.028787/12.568055;
DINOv2-L 518 13.032639/12.886954/12.309004. Matched DINOv2-L PCA128:
12.480019/12.285067/11.548685 (retained variance .609735). Removing PCA helps
the latter classifier, but neither beats the neural head. No full promotion.

Four-layer extraction completed all 3074 objects. Matched screen results:
four layers 13.031226/13.095559; zeroed-earlier-layer control
12.765026/13.153508. Deltas +.266200/-.057948; both candidate scores also
below compact single-layer 336 baseline 13.337997/13.285052. Reject this
four-layer representation/head configuration for full training.

## Spatial patch dispersion instead of mean

Next hypothesis uses label-free patch population standard deviation rather
than mean, retaining CLS unchanged and identical feature width/head. This
tests whether within-view feature heterogeneity is more discriminative than
average appearance. It is a hypothesis, not an established defect detector;
object/background variation may also dominate the signal. Exact same approved
DINOv2-L reg4 weights, 336 pixels, split and image transforms.
Added `--patch-pooling std` for single-layer extraction. Existing mean default
unchanged; incompatible fine-tuning fails explicitly instead of silently
switching representation. Smoke: two real objects, shape (2,6,2048), finite,
nonnegative std, CLS agrees with baseline (atol/rtol .01). New unit test
checks prefix exclusion and numerical population std; 70 tests pass.
Full screening extraction launched at `data/dinov2_lreg336_patchstd_screen`.

## Train-only visual channel standardization

Previous goal turn made progress: rejected multi-layer configuration and
completed no-PCA comparisons; patch-std extraction remains confirmed live.
New CPU ablation fits per-feature mean/std across training objects and views,
clips standardized inputs to +/-10, retains original head LayerNorm and
architecture. Saved visual_scaler.npz allows replay. Calibration/screen never
enter fitting; unit test verifies this explicitly (71 total tests pass).
SigLIP scores 13.243241/13.488022 vs 13.625639/13.546130: reject.
DINOv2-L 518 scores 13.429477/13.516287 vs 13.256482/13.491898:
deltas +.172995/+.024389. Before full promotion, launched matched additional
seeds 44/45 (`dinolreg518_standardization_extra` and
`dinolreg518_standardization_control_extra`). Reused screening remains a
development estimate; two positive seed deltas do not establish significance.

Extra seeds completed: standardized 13.364474/13.563110, controls
13.558613/13.122534. Four-seed deltas +.172995/+.024389/-.194139/+.440575;
mean +.110955, shared row-bootstrap 95% [-.179398,.421561] (200 resamples,
seed2026, fixed models/thresholds; excludes selection/training uncertainty).
This averages metric differences, not predictions. Evidence too weak for
expensive promotion, and absolute scores remain below current SigLIP screen.
Patch-std extraction completed all 3074 rows; launched
`dinolreg_patchstd_screen`, selected geometry, seeds42/43, unchanged head.

Patch-std final: 13.351007/13.158084 versus patch-mean control
13.337997/13.285052. Deltas +.013011/-.126968, no consistent improvement.
Reject replacing patch mean with std in this configuration. Both screening
campaigns of this continuation are terminal; no ongoing training is implied.
No individual-model >16 result obtained.

## New pretraining task: SAM spatial encoder

Previous continuation completed visual-standardization and patch-std screens,
both with insufficient promotion evidence. No stale training was restarted.
kNN was inspected and not repeated: earlier DINOv2/SigLIP scores already weak.
Research: https://github.com/facebookresearch/segment-anything and exact
https://huggingface.co/timm/samvit_base_patch16.sa1b model card. Both explicitly
identify the model license as Apache-2.0; code implementation timm Apache-2.0.
Added exact checkpoint to reviewed allowlist. Hypothesis: segmentation-trained
spatial neck features may capture shape/fragmentation differently from
classification/self-supervised descriptors. Not evidence of superior F1.
Use 512px for bounded screening (native checkpoint is 1024px), six full views,
channel mean/max of the 256-channel spatial neck map, same geometry/head/split.
No segmentation masks, prompt decoder or new labels are used in this probe.

First two-object smoke failed because passing img_size=512 at model creation
changed relative-position parameter shapes before checkpoint loading. Fixed by
constructing SAM at native size and using its supported dynamic interpolation
in forward for 512px inputs; no checkpoint entries are dropped. Fresh smoke
directory `sam_b512_smoke_v2`; failed directory retained and incomplete.
Spatial descriptor and license tests added; 72 tests passed before the
native-size loading correction, subsequent real smoke checks that correction.

Corrected smoke completed: shape (2,6,512), all finite, spatial means no larger
than maxima (tolerance .01), completion rows verified. Started full fixed-ID
screening extraction `data/sam_b512_screen` with batch2/workers2. Subsequent
head test: images_only and selected geometry, seeds42/43. No SAM F1 yet.

## Parallel to SAM: smaller SigLIP head and 3D license research

Previous goal turn made concrete progress by implementing/verifying SAM
extraction; its current GPU process is live. Inspected Uni3D, OpenShape and
ULIP primary repositories/model hosts. No explicit permissive checkpoint grant
established in the inspected sources; details in pretrained_licenses.md.
No unsupported point-cloud dependencies installed or weights promoted.
On CPU launched SigLIP width128 vs existing width256 control, eight epochs,
seeds42/43, selected geometry. This tests lower head capacity/regularization
without another encoder pass; increasing width512 was previously rejected.
Flag `--head-width` preserves default256 and records width in manifest.

Width128 screen: 13.787849/13.739861 vs local width256
13.625639/13.546130, deltas +.162210/+.193731. Launched paired expanded
candidate/control (`siglip_head128_expanded`, `siglip_head256_expanded_control`):
all fold2 train, same500 calibration IDs and remaining fold1 screen. Eight
epochs, seeds42/43; do not equate these scores to full fold0 validation.

Expanded width128: 13.806263/13.840529, width256 control:
13.568228/13.973162. Deltas +.238035/-.132633: small-screen advantage did not
replicate across both expanded seeds. Do not promote to full fine-tuning on
this evidence. Added width-capacity/gradient test; 73 tests pass.

SAM extraction now completed 3074 rows. Launched `sam_b512_screen_v1`,
images_only and selected, seeds42/43, original fixed manifest. This is the
first completed-cache SAM classifier evaluation, not a restart of extraction.

SAM screen final: images_only 8.795694/9.042270; with selected geometry
11.658819/11.905101. Far below DINOv2/SigLIP controls. Reject the 512px
mean/max neck-descriptor configuration for full training; this does not
establish that native-resolution SAM masks or all SAM representations fail.
Both CPU head probes and the GPU extraction are terminal at this point.
No >16 model obtained; current eligible full-model leader is unchanged.

## Joint DINOv2/SigLIP feature head (not prediction averaging)

Previous goal continuation made progress: completed SAM screening and expanded
SigLIP capacity comparison, rejecting their configurations. New bounded CPU
probe uses two frozen open-license encoders feeding one jointly learned
classifier. This is explicitly a two-backbone system, not a single backbone
and not an average/blend of separately trained model predictions. Concatenate
per-view pooled halves then patch halves, preserving view alignment. Secondary
cache completeness, IDs and weight license are checked before use. Neither
encoder nor label preprocessing sees held-out labels.
Launched DINOv2-B336+SigLIP2 and DINOv2-L518+SigLIP2, selected geometry,
seeds42/43, fixed original screening. Reports `dinob_siglip_feature_fusion`
and `dinolreg_siglip_feature_fusion`. Absolute comparison with original heads
is an end-to-end configuration comparison, not parameter-count-matched
attribution. Only promote with reliable gain over the stronger single encoder.

Results: B336+SigLIP 13.717919/13.264310; L518+SigLIP
13.573872/13.707418. Against single SigLIP 13.625639/13.546130, both
configurations have mixed seed deltas. Reject these raw feature concatenation
configurations for full training. 74 tests pass including encoder half/view
layout, shape rejection and source preservation. All probes above completed.

## Train-time random view subsets

Previous continuation completed two feature-concatenation experiments and
rejected their inconsistent gains. New independent CPU screens train with
four sampled views per batch, evaluate/calibrate with all six. Labels and
geometry remain unchanged. Hypothesis: reduce reliance on a few favorable
views. Risk: removing diagnostic views makes some defect targets ambiguous.
Separate seeded view generator avoids consuming the global dropout RNG for
sampling; default six-view control returns its exact input without RNG draws.
No model parameter count change, positional variant explicitly unsupported.
SigLIP and DINOv2-L518 runs: `siglip_four_views_train`,
`dinolreg518_four_views_train`, fixed 8epochs/seeds42,43/selected geometry.

Completed: SigLIP 13.596270/13.365525 versus 13.625639/13.546130 (both worse).
DINOv2-L518 13.372556/13.358653 versus 13.256482/13.491898 (mixed).
Reject four-view sampling in this regime; no full training. 75 tests pass,
including deterministic unique-view selection and unchanged full-view path.

## Full-depth SigLIP2 adaptation

Previous turn completed view-subset probes and rejected them. Frozen-feature
micro-ablations have not closed the score gap. New full-fold experiment trains
all27 transformer blocks (patch embedding/pretrained attention pool remain
frozen under the existing block-selection implementation), versus previous
last4-block fine-tuning. Same approved Apache-2.0 SigLIP2 checkpoint, source
`models_siglip2_so400m_bce/fold_0.pt`, fold0, seed42, geometry and learning rates.
Added gradient checkpointing to bound memory; checkpointing is computational
recomputation, not additional model ensembling. Real 8-step smoke completed:
412589121 trainable parameters including head, 4.3seconds, peak8431992832bytes,
tracked backbone update max1.049041748046875e-5, finite nonzero gradients.
76 tests pass including all-block gradient propagation on the small mock.
Started `models_siglip2_fullblocks`, 3epochs, batch1 accumulation8, workers2,
log `reports/siglip2_fullblocks.log`. Rough smoke-based training time ~1hour
per epoch excludes validation and variability. No fine-tuning score yet.
Same-fold warm-start/checkpoint selection remains development evaluation;
compare saved predictions with the established cross-calibration protocol.

## Parallel quality-balanced sampler probe

Full-depth SigLIP confirmed live (PID294757), first100 steps completed;
previous continuation made progress by verified smoke and full training start.
Independent CPU experiment balances expected sampling mass between good/low
training objects, with replacement and unchanged number of samples per epoch.
BCE positive weights are recomputed from expected label supports under this
training sampler, not from calibration/screen. This tests a combined sampling
and corresponding loss-weight adjustment, not isolated weighting attribution.
Calibration/screen preserve natural prevalence; thresholds use calibration
only. Risk: fewer distinct bad objects per epoch and weaker defect learning.
Runs `siglip_quality_balanced`, `dinolreg518_quality_balanced`, seeds42/43,
8epochs, selected geometry, same controls as preceding single-encoder screens.

Completed: SigLIP 13.460418/13.594486 (mixed versus13.625639/13.546130),
DINOv2-L518 12.958551/12.976364 (both below13.256482/13.491898).
Reject this balancing configuration. Quality F1 itself was .700337/.701987
for SigLIP and .650685/.662021 for DINOv2; no hidden >16 improvement in
the total metric. 77 tests pass; full-depth fine-tuning continues separately.

## Label-query cross-attention head

Primary research: https://arxiv.org/abs/2111.12933 (ML-Decoder). Our independently
implemented adaptation uses 11 learned queries, four-head cross-attention to
six projected view tokens plus one geometry token, residual FFN and label-wise
output weights. No label self-attention/group decoding/word queries; not an
exact reproduction, no upstream pretrained weights or source copied. Existing
approved image encoders stay frozen. This is one classifier, no prediction
averaging. Fixed8epochs/seeds42,43/calibration protocol. CPU runs
`siglip_query_head`, `dinolreg518_query_head`; full-depth SigLIP GPU training
confirmed live separately. Previous continuation completed sampler experiments
and rejected them, rather than only waiting on this GPU job.

Query-head completed: SigLIP 13.048542/13.265242, DINOv2-L518
13.195138/12.912596, all below their matched encoder's existing head results.
Reject this query-head configuration for full training. 78 tests pass,
including output shape, view permutation invariance and finite nonzero
query/visual/geometry gradients. GPU fine-tuning remains active, no score yet.

## Visual audit of strongest completed single model

`audit_siglip_quality_cases.py` reconstructed cross-calibrated fold0 predictions
of `models_siglip2_finetune`; score14.16381464 exactly matches the established
result. Saved six highest-margin quality mistakes (three false-good and three
false-low) in `siglip_quality_cases.json` and `.png`; main agent inspected the
image. False-good cases: two lowpoly labels, one simple. False-low cases:
organizer-good thin/wired assembly, an object with large 3D text, and a simple
plate-like construction. In particular the 3D-text object appears in tension
with the written abstract criterion. These are review candidates, not automatic
relabeling and not an estimate of dataset-wide label error rate. No labels or
rows changed; no held-out test truth inferred.

Motivated bounded robust-loss probe by https://arxiv.org/abs/1805.07836:
independent binary GCE adaptation (1-p_correct**q)/q, q=.7, existing positive
weights, same eight epochs/seeds/split. Implemented stably with log probability
and expm1; no upstream weights/code copied. Not a reproduction of the paper's
multiclass experiments. Runs `siglip_robust_gce`, `dinolreg518_robust_gce` on CPU
while full-depth GPU training remains unchanged. Risk: downweighting genuinely
hard rather than mislabeled examples. Prior turn made progress completing and
rejecting query-head probes; current work adds directly inspected error evidence.

GCE small-screen final: SigLIP13.887189/13.741438 versus13.625639/13.546130,
deltas+.261549/+.195309. DINOv2-L51813.433039/13.112367, mixed versus
13.256482/13.491898, not promoted. SigLIP expanded probe launched as
`siglip_robust_gce_expanded`, compare existing exact width256/BCE expanded
control `siglip_head256_expanded_control`. An improved loss is not proof that
suspected labels are wrong. 79 tests pass, including GCE finite extremes,
BCE limiting behavior and loss ordering for correct predictions.

Expanded GCE final13.575184/13.842848 vs BCE13.568228/13.973162:
deltas+.006956/-.130314. Small-screen improvement did not survive expanded
two-seed comparison; reject this q=.7 configuration for full training.
Visual audit remains useful review evidence, but does not justify changing
labels, deleting hard examples or claiming noise explains the metric ceiling.

## R-Drop consistency on frozen SigLIP head

Research: https://arxiv.org/abs/2106.14448. Adapted to independent Bernoulli
outputs with symmetric KL=.5*(sigmoid(a)-sigmoid(b))*(a-b), two stochastic
dropout forward passes during training, averaged weighted BCE plus KL. One
deterministic forward at inference, one model's weights; not prediction blend.
CPU probes strengths .1 and1, same8epochs/seeds42/43 and split, reports
`siglip_rdrop_01`, `siglip_rdrop_1`. Also launched matched two-pass BCE control
`siglip_rdrop_two_pass_control` to separate KL effect from averaging two noisy
training losses. No new pretrained weights/code imports. Full-depth fine-tuning
confirmed live independently at step1500/5961 epoch1. Previous turn added a
visual audit and completed/rejected expanded GCE rather than only waiting.

Completed R-Drop .1:13.597534/13.655438; weight1:13.562355/13.408936;
two-pass BCE control13.698275/13.351729. Both KL strengths have mixed
effects versus matched two-pass control, neither consistently beats original
single-pass BCE13.625639/13.546130. Reject these configurations for full
training. 80 tests pass; KL test covers identity, symmetry, nonnegativity and
finite extreme-logit gradients. Full-depth GPU fine-tuning still running.

## Larger CNN feature backbone

Previous continuation completed/rejected R-Drop probes, not merely waiting.
New candidate: `convnext_large.fb_in22k_ft_in1k_384`, exact model-card license
Apache-2.0 at https://huggingface.co/timm/convnext_large.fb_in22k_ft_in1k_384.
197.8M-parameter ImageNet22k->1k CNN, native384px, distinct from prior DINO/SAM
feature families. No assumption its ImageNet advantage transfers to mesh F1.
Added exact license allowlist entry; extractor spatial-map branch now supports
ConvNeXt without transformer-only img_size/blocks assumptions. Same per-view
mean/max features and fixed screening IDs. Real two-object smoke launched
beside live SigLIP training after checking ~5GB device memory headroom; batch1
limits the new extraction footprint. Full model training is not yet approved
by a score; first need smoke and frozen-head screening.

Smoke completed: (2,6,3072), finite, channel means <= maxima within .01.
No OOM alongside existing training. Full fixed-ID extraction started at
`data/convnext_l384_screen`, log `convnext_l384_extract.log`, batch1/workers2.
SigLIP still live; parallel GPU use can slow both jobs and is not a claim of
higher aggregate throughput. 80 tests pass after extractor compatibility change.

## Open pretrained tabular classifier research/probe

Primary sources: https://github.com/soda-inria/tabicl and
https://huggingface.co/jingang/TabICL-clf. Exact v1.1 weights are BSD-3-Clause;
new default v2 host was not verified, so explicitly use reviewed legacy file
`tabicl-classifier-v1.1-0506.ckpt`, revision
eaf789a9b25ee8486d6f48997ba076f850bbc30b, automatic downloads disabled.
Installed tabicl2.2.0 and missing einops0.8.1 with --no-deps; no existing
dependencies upgraded. Optional pins in requirements-tabicl.txt. Library import
works. n_estimators=1, one normalization, no prediction ensemble. CPU smoke
`smoke_tabicl.py`:128 learning rows/32 selected geometry features,8 calibration
queries; query labels never used, no performance metric. Started while both
GPU processes remain live. Previous turn verified/started ConvNeXt rather
than just waiting on SigLIP. A successful smoke is not a >16 result.

TabICL2.2.0 failed strict loading of the old v1.1 checkpoint (changed column
embedding/attention parameterization). No missing weights ignored. Replaced
only newly installed tabicl with version0.1.4 and updated optional pins/version
name for the old API; retried smoke in tabicl_smoke_v014.log. Existing image
training dependencies unchanged. Licensing remains tied to the same weight
file, not the different unverified default v2 repository.

Compatible0.1.4 smoke completed in2.3437seconds: finite normalized (8,2)
probabilities. ConvNeXt cache completed all3074 rows; launched images_only
and selected two-seed head comparison `convnext_l384_screen_v1`.
In parallel launched `siglip_pca_tabicl`: train-only PCA128 + selected geometry,
same1553/500/1021 split as previous PCA+CatBoost/logistic. Eleven independent
binary contexts use the same frozen TabICL checkpoint (one estimator per
output, no averaging of multiple predictors of the same label). This is an
in-context classifier, not newly gradient-trained TabICL weights. CPU4threads,
one normalization, local reviewed weights only; label completion logged.

ConvNeXt frozen-head final: images_only11.296346/11.425787, selected geometry
12.287613/12.527010. Reject this frozen spatial mean/max configuration for
full training; this is not an evaluation of end-to-end ConvNeXt-L adaptation.
TabICL CPU process299733 confirmed live (31seconds,~6.5GB RSS), no complete
multi-label score yet. Full-depth SigLIP training remains active independently.

## Margin classifier comparison on the same compressed features

Revalidated SigLIP PID294757 at epoch1 step3200/5961 and TabICL PID299733
running; neither has completed validation yet. Previous continuation completed
ConvNeXt screening and established/started compatible TabICL, genuine progress.
Started CPU `siglip_pca_svm`: RBF SVC, C=.1/1, gamma='scale', seed42, no class
weighting, probability=True. Its internal probability calibration uses only
the1553 training rows; outer500 calibration rows still exclusively set decision
thresholds,1021 screen rows score performance. Same train-only PCA128 and
geometry pipeline as logistic/ridge/CatBoost/TabICL, not a feature-comparison
confound. Eleven binary outputs, no averaging between separate predictors of
the same label. Hyperparameter screen is development model selection.

SVM completed: C=.1 score12.406429, C=1 score12.898701; below existing SigLIP
neural-head screens, reject full promotion. Library emits a future deprecation
warning for probability=True, but current runs completed successfully; pin API
version if this experiment ever needs exact replay. 80 tests pass. TabICL
completed first label abstract at90.9seconds and remains live; this is partial
progress, not a complete score. Full-depth SigLIP remains live separately.

## Spatial mesh distribution features

Previous continuation completed/rejected SVM. Both SigLIP and TabICL remain
confirmed live, so no restart/wait-only turn. Audit of stat_features.py found
global mesh summaries and rendered occupancy, not an explicit3D spatial grid.
Added label-free centroid distributions on4^3 and8^3 grids: normalized triangle
counts and normalized surface area,1152 features. Center bounding box and use
isotropic longest-axis scaling (retain aspect ratio/orientation). At most200k
uniformly sampled faces, seed42, to bound allocation; this is an approximation,
not exact occupancy/volume or exact full-mesh area at high face counts.
Large triangles are assigned by centroid, not rasterized, a known limitation.
Source vertices/faces and labels unchanged. Strictly reject malformed/nonfinite
arrays; empty or zero-extent meshes yield zero features. Unit test covers
translation/scale invariance, grid normalization and invalid indices.81 tests
pass. Eight real objects smoke completed (8,1152). Full3074-ID extraction
launched at data/spatial_mesh_screen, two CPU workers; metadata written only
on successful completion. Next compare addition with a zero-feature matched
head-dimension control, using train-only scaling.

### Spatial centroid grids: completed fixed-screen probe

Extraction completed all3074 objects in190.79seconds,1152 finite features per
object. Added strict cache/ID validation and train-only standardization to
screen_feature_ideas.py, with --spatial-cache and --zero-spatial matched control.
Scaler is saved with the run.82 unittest tests pass, including ID alignment,
missing-ID rejection and proof that held-out extreme values do not affect
training normalization. Initial pytest invocation failed because pytest is not
installed; the repository's unittest runner succeeded without dependency changes.

SigLIP2+selected geometry+spatial grids scored13.237115/13.253713(seed42/43),
below original compact control13.625639/13.546130 on both seeds. Seed42 matched
zero-spatial control scored13.455877, also above candidate. Reject this raw
centroid-histogram concatenation; no full-scale training or submission promotion.
This does not rule out learned spatial encoders or rasterized surface occupancy.
Results: reports/siglip_spatial_screen and reports/siglip_spatial_control.
Concurrent SigLIP2 full-block fine-tuning and TabICL remain active, without
completed new validation scores at this observation.

### Modality-separated normalization before fusion

Tested one-head change: replace global LayerNorm over concatenated visual
mean/max/std and geometry embeddings by independent visual and geometry
LayerNorms. Same affine parameter count; all subsequent classifier layers,
initialization RNG, seeds and fixed screen protocol unchanged. No probability
ensemble and no new encoder.83 unittest tests pass, including modality isolation
and finite backward gradients.
SigLIP2 scores13.699737/13.478760 vs13.625639/13.546130: mixed, no promotion.
DINOv2-L518 scores13.454222/13.498330 vs13.256482/13.491898:
deltas+.197740/+.006432. Second delta is tiny; launched extra seeds44/45
candidate and matched baseline before considering larger validation.
Outputs: siglip_separate_fusion_norm, dinol518_separate_fusion_norm,
dinol518_separate_fusion_norm_extra, dinol518_fusion_control_extra under reports.

TabICL v1.1 completed all11 labels in821.82seconds: fixed-screen score
11.884503(qualityF1 .586301, weighted defectF1 .602149). This single-estimator
PCA128+geometry setup is substantially below the neural head and existing
PCA classifier probes; reject full-data promotion. Exact reviewed BSD checkpoint
and package versions remain recorded for reproducibility. Result:
reports/siglip_pca_tabicl/results.json. No metric inferred from earlier partial
label logs. SigLIP2 full-block epoch1 training finished5961steps and is entering
validation; no epoch validation result available yet.

Additional normalization seeds44/45 completed: DINO-L518 candidate
13.312933/13.172661 vs matched control13.558613/13.122534. Four-seed mean
delta approximately+.00215, with mixed individual deltas. Reject promotion;
initial two-seed gain did not survive confirmation.

Started separate CatBoost MultiLogloss screens on full pooled SigLIP2 and
DINO-L518 descriptors (--pca-components0), retaining selected geometry.
Prior CatBoost probes used PCA128: this explicitly tests whether nonlinear
trees benefit from discarded embedding channels. Same fixed split,400 trees,
depth4/6,seed42,4 CPU threads per process, calibration-only thresholds.
No encoder extraction or license change and no model probability blending.
Outputs reports/siglip_raw_catboost and reports/dinol518_raw_catboost.

### Explicit label dependency probe: probabilistic classifier chain

Added --model chain to screen_pca_logistic.py and launched SigLIP2 PCA128
plus selected geometry. One chain of logistic classifiers, C .01/.1/1 matched
to existing independent logistic controls. Defect order determined solely by
training prevalence, quality last. Three-fold stratified internal prediction
features, seed42, chain_method predict_proba; reject insufficient class counts.
Calibration/screen truth never enters model input or training. Outer fixed
screen and calibration remain unchanged. This tests a sequential multilabel
model, not an average of independently trained prediction systems. Full train
preprocessing before internal chain CV remains a development approximation;
no outer calibration/screen rows enter preprocessing fit.
Primary API documentation checked against installed sklearn signature:
https://scikit-learn.org/stable/modules/generated/sklearn.multioutput.ClassifierChain.html
Output reports/siglip_pca_chain. DINO-L518 PCA128 CatBoost matched control
also launched at reports/dinol518_pca_catboost_control, so the raw descriptor
comparison uses the same backbone and resolution rather than earlier336cache.

Classifier chain completed in37.04seconds: C .01/.1/1 scored
12.857367/12.546575/11.859557. Independent logistic matched controls were
12.847017/12.471849/11.824278. Small improvements do not approach the existing
neural head13.625639/13.546130, so no full-data promotion. This is evidence
against this PCA+linear chain configuration, not against all label-dependency
architectures. CatBoost comparisons and SigLIP2 validation remain live.

SigLIP2 full-block epoch1 cross-calibrated score14.006637 vs previous last-four
block best14.163815: delta-.157177, paired bootstrap95%[-.485812,.190756].
Same-row tuned14.180602. Training proceeds to epoch2; this is interim evidence,
not a completed three-epoch verdict. reports/siglip2_fullblocks_epoch1_comparison.json.

### Auxiliary defect-count task

Added optional eleven-way count classifier from the same pooled visual and
geometry representation to FrozenViewHead. Train with BCE+.1*countCE, counts
derived only from ten training defect labels. Inference still returns original
eleven logits, no count-based averaging/postprocessing. Matched --count-control
creates and executes the identical auxiliary branch but weights CE by zero,
preserving parameter initialization and RNG relative to candidate. This avoids
mistaking altered initialization for a multitask benefit. Mixup and two-pass
loss combinations are rejected in this bounded probe. Fixed SigLIP2 screen,
seeds42/43,8epochs. Runs reports/siglip_count_aux and siglip_count_control.

Count auxiliary small-screen completed:13.593923/13.765955 versus matched
control13.573163/13.624173, deltas+.020760/+.141782. Compared to original
no-branch baseline13.625639/13.546130, seed42 remains slightly worse, so this
is not robust promotion evidence yet. Launched expanded split candidate and
matched control(seeds42/43) at reports/siglip_count_aux_expanded and
siglip_count_control_expanded.84 unittest tests passed, including same normal
inference outputs and finite shared-encoder gradients from count loss.
DINO-L518 PCA128 CatBoost control completed12.775693/12.729913(depth4/6),
raw-feature candidates still training.

Expanded count auxiliary completed13.992588/13.862072 vs matched controls
13.631993/13.896301: +.360595/-.034229. Original no-branch expanded baseline
13.568228/13.973162 also yields mixed direction. Do not promote to expensive
fine-tuning based on the favorable first seed; consistent gain not established.

### Explicit missingness indicators

Neural preprocessing currently median-imputes missing geometry. Added optional
binary missingness columns, selected for variation on training rows only,
then masked by each run's allowed feature set. Matched zero-indicator control
preserves head dimension/initialization. Source meshes and labels untouched.
This distinguishes unavailable values from actual near-median observations;
it does not presume missingness is itself a defect. Launched fixed SigLIP2
screen seeds42/43 at reports/siglip_missing_indicators and siglip_missing_control.
New test verifies held-out-only missingness cannot select an indicator column.

Missingness probe completed13.612577/13.558580 vs dimension-matched control
13.591193/13.363792. Original baseline13.625639/13.546130: essentially no gain
over the original predictor despite apparent gain over padded control. Do not
promote on that architectural-control difference alone. Next research branch
identified an explicitly MIT Point-MAE weight release in authors' hanx/Mamba3D
model repository; exact revision/license audit in pretrained_licenses.md.
Checkpoint download/inspection initiated; no 3D encoder metric claimed.

### Local pretrained point-patch stem: full screen extraction

Inspected checkpoint tensors: the parent encoder is Mamba3D, not a vanilla
Point-MAE transformer despite pretrain_pointmae path. Implemented only its
Point-MAE-style local embedding stem using MIT upstream code and retained
license notice. Strictly load all stem parameters and batchnorm buffers; no
Mamba blocks/positional features copied or implicitly ignored as if reproduced.
Eight real meshes gave finite(8,1152) mean/max/std descriptors in1.05seconds.
Group construction:2048 surface-area samples,64FPS centers,32nearest neighbors,
centroid-centering and unit-radius scaling, seed42. For>200kfaces uniformly
subsample candidate faces before area sampling (documented approximation).
Degenerate/invalid meshes raise rather than silently returning good features.

Started complete fixed3074-ID extraction for pretrained stem and identical
random-initialized stem, in parallel CPU processes. This control will distinguish
pretraining benefit from an additional random nonlinear geometric projection.
data/point_patch_screen and data/point_patch_random_screen; log files
reports/point_patch_extract.log and reports/point_patch_random_extract.log.
Require complete marker and finite aligned cache before classifier evaluation.

Raw pooled CatBoost interim depth4 scores: SigLIP2 13.274512 vs PCA128 control
13.066687; DINO-L518 13.222212 vs PCA128 12.775693. Both remain below neural
heads; depth6 jobs remain live. SigLIP2 full-block epoch2 also live. Colab
full-data submissions remain blocked on GPU allocation, not started locally.

Prepared scripts/screen_point_patch_triplet.py to evaluate completed 3D caches
with three matched heads: pretrained stem, random stem, zero-feature control.
Strict preflight checks fixed ID order, unique complete shape, finite values,
random-vs-pretrained provenance, matching checkpoint/seed and label-free flag.
The script refuses incomplete extraction rather than consuming partial rows.
It runs the three classifiers in parallel and records per-seed deltas, also
retaining the original compact SigLIP2 baseline for comparison. Added a test
for provenance and reordered-ID rejection. Extractors confirmed live with
progress logs; classifier triplet not launched before complete caches exist.

### Normal-map appearance ablation

Eight training PNGs checked after decoding RGB/127.5-1 and excluding near-white
background: median vector norms1.000,1.000,1.013,1.000,1.000,.998,1.000,1.000.
Consistent with normal maps but not proof for all pixels/scenes; antialiasing
and mixed pixels account for non-unit tails (one p90 norm1.422).
Added optional --normal-shading extraction: normalize decoded vectors, fixed
light direction(.4,.6,.7), intensity .2+.7*max(dot,0), gray replicatedRGB,
preserve near-white background. No crops/view/scale changes; no new weights.
This is an approximate appearance transform, not a physically correct rendered
view or a guarantee that coordinate-frame assumptions hold. It may remove
useful directional cues; test rather than assume benefit.
Unit test verifies dimensions, foreground/background separation, determinism,
and identical RGB channels. Shaded-cache fine-tuning currently fails explicitly
to prevent silently using raw-color preprocessing. Two-object SigLIP2 smoke
launched at data/siglip_shading_smoke before any full extraction decision.

Smoke completed finite(2,6,2304) descriptors. Started full fixed3074-ID shaded
cache at data/siglip_shading_screen, batch1/workers2, alongside ongoing jobs.
No shaded validation result yet; existing raw SigLIP2 screen remains control.

Local3D extraction completed all3074 objects for both conditions, shape
(3074,1152), pretrained553.07seconds/random554.93seconds. Launched
scripts/screen_point_patch_triplet.py after completion: exact cache provenance
and alignment validated before dispatch of three parallel fixed-screen heads.
No classifier metric claimed from extraction completion alone.

3D triplet completed: pretrained13.586032/13.589360; random
13.397710/13.541950; zero13.455877/13.335372. Pretraining beats both controls
on both seeds, but original unpadded SigLIP2 baseline13.625639/13.546130 has
essentially the same mean. Do not claim an overall model improvement.
To test more compact integration, launched a matched triplet with train-only
PCA64 of standardized 3D features followed by train-only projected scaling.
Same64 extra columns/architecture in pretrained,random,zero runs. Scalers and
PCA components are saved, fitting is restricted to training IDs; unit test
perturbs held-out rows and verifies unchanged fit/transformed training rows.
Output reports/point_patch_triplet_pca64. PCA BLAS limited to4threads.

PCA64 triplet completed: pretrained13.342925/13.780054; random
13.450331/13.618621; zero13.423466/13.703753. Mixed directions vs both
controls, approximately zero mean delta vs zero control. No promotion.
Raw CatBoost depth6 completed SigLIP2 13.219684 and DINO-L518 13.025380;
both below their own depth4(13.274512/13.222212), and below neural head.
No further full-scale training of these probes.

Shaded SigLIP2 cache completed3074 IDs. Fixed-screen scores13.589690/13.873812
vs original raw13.625639/13.546130: mixed(-.035950,+.327682). Launched extra
seeds44/45 with explicit raw-image matched controls before promotion:
reports/siglip_shading_extra and siglip_raw_shading_control_extra.

Shading extra44/45 completed13.802398/13.557028 vs raw13.647218/13.645471,
deltas+.155180/-.088443. Across four seeds directions remain mixed; small mean
gain is not sufficient evidence to replace raw preprocessing in requested
full-data refits. Keep those recipes unchanged.

### Complementary raw / shaded descriptors, matched screening

Launched a single jointly trained head on concatenated raw and shaded SigLIP2
descriptors, alongside a same-width raw/raw duplicate control. Both use the
existing fixed screen, selected geometry, seeds42/43, eight fixed epochs, and
calibration-only thresholds. No prediction blending and no additional weights.
Reports: siglip_raw_shaded_joint and siglip_raw_duplicate_control. This tests
complementarity rather than replacing raw input; compare against both the
duplicate control and original compact head before any promotion. Runs launched;
no result claimed yet. Requested full-data refit recipes remain unchanged.

Raw/shaded joint completed13.603300/13.722937 versus duplicate control
13.715645/13.586375. Mixed directions and negligible mean gain versus matched
control; do not promote. Original compact baseline remains a separate check.

### EMA screening

Added optional --ema-decay using PyTorch AveragedModel/get_ema_multi_avg_fn:
https://docs.pytorch.org/docs/main/generated/torch.optim.swa_utils.AveragedModel.html
Update after every optimizer step; first update copies current weights. Evaluate
one final averaged-weight model, not averaged predictions; no validation-based
checkpoint choice. Defaults preserve original training. Two unit tests verify
recurrence, source-model independence, disabled path and invalid coefficients.
Launched parallel decay .95/.99 screens, seeds42/43, existing SigLIP2 geometry
baseline and fixed8epochs. Outputs reports/siglip_ema095 and siglip_ema099.
These are screening-only results, not evidence of >16 until measured.

Colab transfer completed SigLIP58chunks; worker6144 confirmed live downloading
PNGs, alongside DINO worker4488. Neither full-refit training completion nor
submission availability is claimed from worker startup.

EMA completed: .95 scores13.605841/13.581893; .99 scores13.633923/13.285554,
against compact baseline13.625639/13.546130. No consistent improvement; reject
expensive promotion of either coefficient.

### Geometry-conditioned visual features (FiLM-inspired)

Source: https://arxiv.org/abs/1709.07871 (general conditioning via feature-wise
affine transformations; this mesh adaptation is a hypothesis, not a paper result).
Optional linear map from128 geometry features to per-channel visual scale/shift,
applied before view aggregation. Zero initialization starts at identity. Matched
control retains identical initialized parameters but supplies zero conditioning,
so only its affine bias learns; the original geometry branch remains active.
No external code or new weights. Unit checks cover initial baseline equivalence,
finite modulation gradients and control isolation. Parallel screens launched at
reports/siglip_geometry_film and siglip_geometry_film_control, seeds42/43,
fixed8epochs and calibration-only thresholds. Full-data Colab snapshots are
unchanged and do not use this experimental layer.

FiLM completed13.258360/13.554342 versus same-parameter zero-conditioning
control13.595822/13.525696. No robust gain; reject promotion.

### Quality marginal bounds

The quality error audit still identifies quality as the largest metric reserve.
Added optional squared-hinge penalty enforcing necessary probability bounds:
max(0,1-sum(p_defects)) <= p_quality <= 1-max(p_defects).
These are union/intersection bounds, not an independence/product approximation;
they do not make the classifier calibrated or guarantee accuracy. No label edits.
Default loss unchanged. Unit tests cover feasible marginals, both violation
directions, analytic penalty and finite gradient signs. Started parallel weights
1 and5 on identical compact SigLIP2 screen, seeds42/43, eight epochs. Reports
siglip_quality_bounds1 and siglip_quality_bounds5. No result claimed at dispatch.

Bound weight1 completed13.544514/13.587301 (mixed). Weight5 completed
13.538384/13.823286; extra seeds44/45 completed13.758398/13.603233 versus
raw13.647218/13.645471. Four-seed directions mixed, mean gain roughly+.09.
DINO-B336 transfer check13.163266/13.128799 versus simultaneously trained
control13.355561/13.190331: both worse, reject this branch.
Launched inexpensive expanded SigLIP check with a fresh simultaneous baseline:
reports/siglip_quality_bounds5_expanded and siglip_quality_bounds_expanded_control,
seeds42/43. This is still screening, not a full-training promotion or independent
test. All thresholds remain fit on calibration rows only.

Expanded bound penalty completed13.847311/13.622391 versus control
13.568228/13.973162. Opposite seed deltas, negative mean; reject promotion.

### Analytical primitive residuals

Started label-free 60-dimensional mesh descriptor extraction on fixed3074 IDs:
residual quantiles/RMS/inlier fractions for best PCA plane, algebraic least-
squares sphere and three PCA-axis approximate cylinders.2048 area-sampled
surface points, seed42; meshes above200k faces first use uniform candidate-face
subsampling. Center/RMS normalization, no labels, no pretrained weights. Cylinder
fits are not globally optimal; sampling and algebraic fitting can miss partial
primitives. Two tests verify synthetic plane/sphere, scale/translation invariance
and finite outputs. Extraction: data/primitive_screen, log primitive_screen_extract.
Auxiliary loader accepts60 or legacy1152 columns; intended next comparison is
SigLIP+primitive descriptors versus same-width zero-feature control. No score yet.

Primitive extraction confirmed live with progress1000/3074. Added dedicated
60-column cache test: shuffled storage IDs align correctly and held-out extreme
values do not influence training mean/std. Full unittest discovery99 tests passes.
Colab workers6144/4488 independently confirmed live, downloads3000/5400 of9633
at this observation; neither is claimed to be training yet.

Primitive extraction completed3074x60 finite features in213.51seconds. Started
matched SigLIP heads at reports/siglip_primitive_screen and siglip_primitive_zero,
seeds42/43, fixed8epochs. Both add60columns; only candidate receives geometry.
Added reusable compare_screen_pair.py with exact split/order checks, fixed
calibration thresholds, mean per-label F1 deltas and conditional paired-row
bootstrap. Split mismatch test passes. Applied to completed quality-bound
expanded experiment: mean-.035844,95%[-.202592,.142455], mean quality F1
delta-.000870; confirms no promotion. Report quality_bounds_expanded_paired.json.

Primitive head completed13.578939/13.493565 versus padded zero-control
13.498766/13.436989. Mean+.068374, conditional95%[-.111287,.241373].
Original compact baseline13.625639/13.546130 still better. Per-label mean F1:
quality+.006383,open+.029578,simple-.006176. Do not claim targeted simple gain.
To remove the input-width/initialization cost, launched --spatial-fill-inactive:
place60 primitive columns into first60 unselected/masked-zero geometry slots,
preserving selected features and head dimensions. Zero auxiliary control should
exactly reproduce original compact head. Slot indices recorded per run. Two
tests cover shape, selected-column preservation, zero-control equivalence and
insufficient-slot rejection. Runs siglip_primitive_slots and its _control.
Colab observation hit a websocket/timeout error; re-polling same session, no
runtime restart or inference that remote workers stopped.

Primitive inactive-slot completed13.576109/13.514976 versus zero control
13.625639/13.546130, exactly reproducing original compact baseline. Both worse;
reject primitive-feature promotion. Apply this now-verified width-preserving
integration to existing local3D stem caches: train-only PCA64, pretrained versus
random stem, reports/siglip_point_slots and siglip_point_random_slots. No new
extraction/weights, same fixed split/seeds42/43. Compare against both random
features and original zero baseline; pretraining-only gain is insufficient.

Local3D inactive-slot finished13.428451/13.535438; random stem control
13.521210/13.659552. Both pretrained seeds below random and original baseline;
reject further local-stem promotion. Parallel research identified an untested
larger open-weight encoder DINOv2 Giant; exact HF revision/license recorded in
pretrained_licenses.md. Pinned4.55GB safetensors download launched without GPU
allocation. Do not start GPU smoke while current full-block fine-tune occupies
most VRAM; download/preparation can overlap. No Giant feature or metric yet.

Giant pinned download completed4,545,971,222byte safetensors. Added optional
half-weight loading before device transfer and view-chunk extraction, with
finite descriptor checks and peak allocation reporting. Default extractor
behavior unchanged; Giant uses pinned HF revision via timm's verified @ syntax.
Chunk-order/equivalence unit test passes. Revised smoke plan after adding hard
per-process allocator cap: free4963MiB, new process capped at20% total VRAM,
FP16 weights and one view per forward. Started two-object smoke at
data/dinov2_giant336_smoke. This is not full extraction, and failure must not
trigger a higher-cap retry alongside the current full-block training.

Giant smoke completed2objects with finite descriptors, peak2,336,188,416bytes.
103 tests pass. Started fixed3074-object extraction at data/dinov2_giant336_screen,
sameFP16/view-chunk1/20%allocatorcap, batch1/workers2. Local full-block training
not restarted. Feature extraction completion will not itself prove score gain.

Giant extraction confirmed progress101/3074, alongside full-block training
epoch3step5800/5961. GPU total13694MiB, no OOM observed. Colab DINO download
9400/9633, SigLIP7000/9633; both worker processes verified live.

### Train-only long-tail compression

Added optional geometry-normalization=asinh. Divide each imputed column by its
training median absolute value (floor1e-6), apply asinh, then training mean/std
and existing clipping. Retains signs and compresses outliers without deleting
objects or using held-out statistics. Scaler saved; test changes held-out rows
and verifies identical fitted statistics/training transforms, zero columns and
monotonicity. Started SigLIP2 and DINO-B336 fixed-screen probes, seeds42/43:
reports/siglip_asinh_geometry and dino_asinh_geometry. Baselines unchanged.

Asinh compact completed SigLIP13.806668/13.555991 vs13.625639/13.546130;
DINO13.586080/13.234233 vs13.355561/13.190331. All four positive deltas,
but seed43 improvements small. Started expanded checks for both backbones and
a fresh expanded DINO control; existing SigLIP expanded control is available.
Outputs siglip_asinh_expanded, dino_asinh_expanded, dino_asinh_expanded_control.

Colab DINO verified all9633PNG checksums, finished head3epochs on8964rows and
entered fine epoch1(step300 observed), GPU1483MiB. SigLIP download7500/9633.
This is confirmed full-data training progress, not completed submission output.

Asinh expanded SigLIP13.756949/13.747634 vs13.568228/13.973162: mixed,
slightly negative mean, no promotion. DINO13.198115/13.456323 vs
13.220605/13.130486: mixed(-.022489,+.325837), positive mean. Started
extra expanded seeds44/45 only for DINO and simultaneous standard control,
reports/dino_asinh_expanded_extra and dino_asinh_expanded_control_extra.
Do not modify in-flight Colab full-refit preprocessing based on these screens.

Expanded DINO asinh extra44/45 finished13.292251/13.626208 versus
13.508915/13.436902. Mixed directions again; no stable full-training promotion.

### Shape-distribution descriptors

Research source: https://pixl.cs.princeton.edu/pubs/Osada_2002_SD/index.php
Adapt D2 pair distances, A3 angles and D3 square-root triangle areas on2048
area-sampled surface points.4096 deterministic distinct-index triples, seed42,
center/unit-radius normalization,32hist bins plus8summary statistics each:
120features. Own implementation, no external code/weights, not exact paper
reproduction. Sampling cap200k candidate faces retained. Test verifies rigid
rotation/translation/scale invariance, finite shape120 and normalized histograms.
Started extraction data/shape_distribution_screen alongside Giant GPU extraction
and Colab full refits. Next screen should fill inactive slots and compare with
original compact baseline, avoiding the previously observed input-width cost.
