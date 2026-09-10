# Полностью нативный Colab Stack7

Результат: [stack7_native_colab.ipynb](../../../../notebooks/stack7_native_colab.ipynb), 78 обычных ячеек, из них 49 с кодом. Предыдущая обёртка над скриптами отклонена пользователем и заменена этим отдельным файлом. Пользовательские изменения старого ноутбука сохранены.

## Вход и выполнение

Единственный пользовательский параметр — `DATA_INPUT`: исходная папка организаторов, TAR или ZIP с train.csv и парами PNG/NPZ train/test. Автоматически обнаруживается CSV списка теста или шаблон submission; все его поля, кроме item_id, игнорируются. Для официального архива без списка применяется проверяемый по SHA256 порядок 669 ID из имён файлов.

Зависимости устанавливаются обычным pip в ядро ноутбука. Публичные pretrained-веса загружаются с закреплёнными revision и SHA256. Ноутбук не использует репозиторий, локальные .py, source ZIP/base64, динамические модули, готовые признаки, OOF, обученные головы или старый submission. Разработческие fragments/builder не являются зависимостями файла.

Отдельные ячейки выполняют проверку данных, геометрические признаки, frozen SigLIP, frozen DINO, CPU nested, каждую GPU nested-ветвь, независимую оценку, CPU full refit, каждую GPU full refit-ветвь, финальную метамодель, калибровку и выгрузку CSV. Завершённые source jobs проверяются по контракту данных и повторно используются. Прерванные jobs архивируются и обучаются заново; повреждённые завершённые результаты не принимаются.

## Сохранённый рецепт

Семь источников в исходном порядке: siglip_current, dino_current, stat_current, convnext_base, convnext_run_a, convnext_geometry, convnext_run_b. Используются исходные шесть ракурсов. Neural recipes, публичные веса, AdamW-математика, historical flip/TTA и порядок ID сверены с лидером.

Метрика: 10 × binary F1(quality=1) + 10 × support-weighted F1(10 дефектов). На каждом из трёх outer folds метамодель обучается на inner OOF development, пороги — на calibration, оценка — на held. Всего 84 source fits. Полный refit семи источников использует все 8964 train-объекта; финальная метамодель — все base OOF. Deployment crossfit calibration не объявляется независимой оценкой.

Исторический LB **14.59367** и historical nested **14.252818** относятся к прежнему запуску рецепта. Новый полный score, LB и submission в этой задаче не получены. Полный 91-source запуск в Colab не выполнялся.

## Проверки

- [Независимый аудит](ADVERSARIAL_REVIEW.md): 12 тестов, изолированные imports/definitions/configuration без доступа к проекту, отсутствие скрытого выполнения кода, численные сравнения голов, forward, TTA, геометрического препроцессора и accumulation-tail, AST-связь с кодом ноутбука.
- [Вложенная интеграция](independent_validation/NOTEBOOK_INTEGRATION_SMOKE.md): actual notebook validation cells, 90 синтетических train + 13 test, 84 nested + 7 full callback jobs, полный meta/cal/export, повторный запуск без повторных fit, проверка ID и plain колонок. Это проверка протокола с fake producers, не ML-результат.
- [Препроцессинг и CPU](NATIVE_PREPROCESS_SMOKE.json): исходные файлы, 87/808 колонок, TAR/ZIP/resume, игнорирование ответов шаблона, nonfinite JSON, partial-first schema, exact CatBoost checkpoint replay на ограниченной синтетической выборке.
- [Реальное обучение на GPU](NATIVE_GPU_SMOKE.json): нативные ячейки, 16 реальных train + 2 test; actual raw geometry 87/808, DINO/SigLIP frozen descriptors и короткое обучение DINO/SigLIP/ConvNeXt. У всех трёх reload checkpoint predictions совпали точно; оба frozen descriptor cache на 16 train-объектах совпали с историческими точно. Использованы только для resource check warm=1, image epochs=1, batch=2, workers=0; настройки доставляемого ноутбука не сокращены. Smoke выполнялся на предыдущем snapshot ноутбука; проверенные neural definitions совпадают с финальным snapshot, последующий diff касался idempotent export.

Исправления независимого review: полные refit ID сортируются; raw row order сохраняется только для внешних folds; submission использует plain названия; extraction batch и TF32/CUDNN mode восстановлены; CPU result/replay API согласованы; повторный export сравнивает значения, а не dtype после CSV roundtrip.

Дополнительная [проверка геометрии](GEOMETRY_PARITY.json) на 16 train + 2 test: порядок всех 808 колонок и NaN-маски совпадают с историческими таблицами; FeatureCleaner сохраняет те же 763 колонки и исключает те же 45. Максимальное численное расхождение combined — 3.64e-10, что также фиксируется как ограничение побайтовой воспроизводимости после CSV roundtrip.

## Воспроизводимость проверок разработки

Команды указаны в [command.txt](command.txt). Builder создаёт обычные ячейки и проверяет nbformat. Тестовый harness может исполнять проверяемые ячейки через exec; в самом выдаваемом ноутбуке exec/eval и динамических загрузчиков нет. GPU smoke требует существующие локальные исходные данные и уже скачанные публичные веса только для быстрого контроля разработки.
