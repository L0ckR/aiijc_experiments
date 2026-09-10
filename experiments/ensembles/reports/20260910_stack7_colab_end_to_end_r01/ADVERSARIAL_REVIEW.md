# Независимая проверка standalone Colab Stack7

Решение: финальный notebook можно передавать как реализацию полного повторного обучения исторического лидера с явно указанными ограничениями проверки. Критических незакрытых ошибок в проверенной сборке не обнаружено. Это не подтверждение завершённого обучения в Colab, повторения CSV или LB 14.59367.

## Проверенная финальная сборка

- Notebook: `notebooks/stack7_lb1459367_colab.ipynb`, SHA256 `d68f09e9557d94bac96c899b9a18b8a716268f42297f1eadc6860c23004c896c`.
- ZIP: `notebooks/stack7_lb1459367_source.zip`, SHA256 `716c2c727275250bab22076a0fdb4e1695bfe16e968123565c19640894de6622`.
- В ZIP 83 файла; 21 ячейка notebook, включая 14 исполняемых ячеек Python. Все 14 разобраны AST без ошибок.
- Встроенный `PAYLOAD_B64`, объявленный `PAYLOAD_SHA256` и отдельный ZIP побайтно согласованы. Source manifest соответствует байтам файлов.
- Финальные orchestration/preprocessing source SHA: `0139a36eb467f2769a83905421d373f8a69cc231a8e4d7c915eb6d4d7c0c3735` / `3012e667e182b61e1b3c11d85ed44e7ae88576323978d3ea2ec7d29787bf4525`. Содержимое ZIP совпало с этими файлами.

Первичная независимая машинная запись: [BUNDLE_AUDIT_FINAL.json](BUNDLE_AUDIT_FINAL.json). Аудитор: `scripts/audit_colab_stack7_bundle.py`.

## Что подтверждено независимо

Из финального ZIP в новый временный каталог выполнены импорты девяти основных модулей: preprocessing, pipeline, оба nested producers, оба full-refit producers, meta builder, exporter и submission auditor. Интерпретатор запущен с `-I`, исходный `PYTHONPATH` удалён, GPU скрыта. Все импортированные локальные модули находились внутри извлечённого пакета; транзитивных импортов из рабочего репозитория не было. Все импорты завершились успешно. Это изоляция исходников с уже установленными локальными пакетами, не чистая установка Colab.

На предыдущем source-identical для соответствующих entrypoints ZIP дополнительно успешно выполнены пять CLI `--help`: CPU/GPU full replay, CPU/GPU nested replay, frozen descriptor extractor. У CPU replay есть исторический неполный импорт `from refit_seven_cpu_producer import ...`: он работает при вызове script как файла, как и делает pipeline; нельзя заменить его на произвольный package import без проверки.

В архив не включены task weights, CatBoost checkpoints, OOF/test probability tensors, frozen descriptor arrays или готовый лидерский CSV. `submission_template.csv` имеет одинаковые нулевые дефекты и quality=1 на всех строках: это шаблон, а не прежние ответы модели. Статическая проверка запретила бинарные model/array assets. На initial ZIP 13 исторических config/fold/template/test-ID assets и семь full-fit job JSON побайтно совпали с оригиналами.

Отрицательные проверки аудитора обнаружили удалённый транзитивный модуль калибровки, изменённый `src/model.py`, вложенный массив, ZIP traversal и несовпадение notebook payload/ZIP. На временных входах raw preflight отклонил отсутствие PNG, пересечение train/test UUID, target-столбец в test CSV и значение train label `1.000000001`. Последний набор проверяет покрытие/схему на файлах-заглушках, а не декодирование изображений или мешей.

## Существенные замечания и их закрытие

1. **Исторический численный путь.** Nested r02 использует исходный `nested_seven_gpu_producer.py`. Actual full-refit использует strict `v2` wrappers, но сохраняет исторический `validated_accumulation_divisor`, включая короткое последнее окно ConvNeXt. Обобщённая замена обоих на новый `accumulation_weight` изменила бы рецепт. Сборка сохраняет фактическое различие. Diff трёх адаптированных исторических GPU runners содержит только удаление требования `/mnt/c/`; проверка принадлежности настроенному model root сохранена.
2. **Standalone paths и dependency closure.** В пакет включены транзитивные modules/entrypoints, а публичные веса загружаются по закреплённым revisions и проверяются SHA. Локальные исторические пути остаются в provenance/config templates, но runtime заменяет их и создаёт новые pins. CPU geometry schema перенесена в явный asset; случайный доступ к старому локальному `catboost.json` не требуется.
3. **Независимая lineage recipes.** Full GPU config сравнивается с отдельно созданным nested GPU recipe, а не с самим собой. Missing declared inputs больше не исчезают молча: исключения ограничены перечисленными историческими выходами, которые pipeline создаёт заново.
4. **Возобновление.** Ячейки сначала ищут сохранённый raw root в WORK state, поэтому новый Colab runtime не должен повторно скачивать 27 ГБ только из-за исчезновения `/content/AIC_data.tar`. Неполная подготовка refit теперь убирает в quarantine и refit root, и model directory, и созданные конфигурации. Отдельно обработаны partial meta/package/export. Исправления видны в финальных исходниках; lifecycle tests перечислены в `PIPELINE_SMOKE.json`.
5. **Совместимость среды.** NumPy 2.5.2 и SciPy 1.18.1 требуют Python >=3.12. Notebook создаёт отдельный Python 3.12.11 через uv и вызывает все scripts этим интерпретатором, не полагаясь на версию Colab kernel. Imports и запуск CUDA-проверки находятся после установки зависимостей.

## Данные, validation и стоимость

Ячейки реально вызывают preprocessing `all`, затем `configure`, nested CPU/GPU и evaluation, затем prepare-refit, full CPU/GPU и export. `--test-ids` передаёт встроенный список только ID: оригинальный архив не обязан содержать отдельный test CSV. Pretrained paths берутся из `state['weights']['paths'][backbone]`, descriptor cache paths совпадают с preprocessing API. WORK/training paths согласованы с pipeline и финальным download.

Семь источников обучаются заново. Публичная frozen extraction не использует target labels; её новые кеши допустимы как результат этого запуска. В nested evaluation метамодель обучается на inner OOF своего dev, calibration использует отдельную часть, outer-held служит оценкой. Full-meta calibration через all-row meta crossfit явно названа deployment-калибровкой, а не новой независимой оценкой. В notebook нет замены обучения прежними probability arrays.

Стоимость обозначена правильно: 84 nested producer jobs плюс семь refits, включая 65 neural producer fits и 26 CPU producer fits; у каждого CPU producer 11 CatBoost-классификаторов. Поэтому «семь моделей» не означает семь коротких fit-вызовов. Указанное старое время full-refit не выдано за прогноз T4. Архив/raw/checkpoints требуют большого дискового запаса; полный протокол может пережить несколько сессий.

## Зависимости и веса

В [DEPENDENCY_PORTABILITY_AUDIT.json](DEPENDENCY_PORTABILITY_AUDIT.json) сохранены первичные exact-version PyPI URLs: все 15 закреплённых версий доступны и имеют Linux cp312 либо pure-Python wheels. Исторический `runtime.json` подтверждает основные ML versions; дополнительные torchvision/Pillow/iterstrat/safetensors/HF Hub версии обозначены как текущий supporting runtime snapshot, без ретроспективного приписывания их старому запуску.

Для всех пяти exact pretrained revisions официальный HF API вернул ожидаемый commit SHA и model-card license `apache-2.0`; exact URLs сохранены в том же JSON. Это проверка конкретных весов, не вывод из лицензии timm и не одобрение других checkpoints. Веса при этой проверке не скачивались. Наличие wheels/model metadata не заменяет проверку driver/CUDA и чистую установку полного набора.

## Предел подтверждения

Прочитан `VERIFICATION.json`: root сообщает 18 passed tests, nbformat/schema/compile/bootstrap PASS; первичные preprocessing smokes охватывают два raw-объекта и реальные frozen DINO/SigLIP forwards. Эти проверки выполняли владельцы соответствующих частей; они не представлены здесь как лично выполненное adversarial обучение. `PIPELINE_SMOKE.json` честно отделяет реальные config/hash gates от synthetic schema-only probability fixtures; fixtures не входят в notebook и не являются измерением качества.

Полный Colab notebook, чистая установка окружения и 91 producer job в этой подготовке не выполнены. Нового validation score, нового submission и нового LB нет. Не подтверждены побайтовое совпадение после нового обучения, длительность T4 или устойчивость всех долгих стадий при реальном обрыве Drive/runtime. Такие ограничения прямо указаны в артефактах и не скрыты за успешными небольшими smoke-тестами.
