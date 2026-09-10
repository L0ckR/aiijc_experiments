# Новый submission: Stack7 + KD43 quality

**Обновление после LB, 10.09 14:17:** 14.537282010798101, примерно **−0.056388** к исходному Stack7. Кандидат отклонён. Ниже сохранён отчёт о локальном выборе до появления LB; он не является текущей рекомендацией. [Результат и идентификатор CSV](leaderboard_result.json).

[Скачать submission_kd43_quality.csv](submission_kd43_quality.csv). Новый файл SHA256 `0a9625a3ab5294f56684c635abf16021069956f5283a6122a8837b8ada76223f` отличается от прежнего best: **6 изменений quality**, все6690 дефектных ячеек сохранены. Good136→142, все6 изменений low→good. Истинные test-метки неизвестны: эти изменения не называются доказанными исправлениями.

Локальное свидетельство: **14.303962 против14.252818, +0.051144** на8964 nested-held объектах, quality TP1038→1037, FP467→445. Плюс есть на каждомouter. Условный95%CI[−0.018641,+0.118771]. Seed43 выбран после результатов; заранее основной mean42/43 оказался хуже. Это экспериментальный кандидат с небольшим наблюдаемым выигрышем, а не независимое подтверждение. Новый LB пока неизвестен.

## Что обучено и экспортировано

Один новый KD40 student seed43 обучен на всех8964 объектах за66.869s,5640 обновлений без пропусков. Frozen six-view SigLIP descriptors и train-only geometry, joint11-output FrozenViewHeadV2, AdamW.0005/.01, cosine40, batch64, T2, loss.5hard+.5T²soft — прежний рецепт. Учитель: final Stack7-meta поверх8964 base-OOF; meta in-sample на train используется только как training target. Семь готовых full-refit компонентов Stack7 сохранены.

Для deployment-калибровки взяты другие массивы: Stack7 meta-crossfit и KD ownouter-held OOF. Прежняя Stack7 calibration изэтих sourceinputs воспроизведена точно. Новая quality-side смесь .8Stack7+.2KD даёт product alpha.7,threshold.32863199400665377; все десять конечных defect-битов берутся изисходного проверенного CSV. Deployment-калибровка не выдаётся за отдельный локальныйscore.

## Воспроизводимость

[Независимый аудит](independent_audit/results.json) PASS: checkpoint identity, начальное состояние, все40 shuffle-порядков, scaler-применение, новый forward669 сточным raw replay, исходные OOF-калибровочные массивы, recipe, новое quality иточные defects/CSV. Producer иaudit завершились сexit0. Веса на внешнем artifactstore по прежнему исключению; пути иhashes в results/config.

[Независимый критик](ADVERSARIAL_OUTCOME.md) поддержал выдачу изменённого кандидата иявное раскрытие posthocвыбора. НаtrainуменьшилисьFP, но наtestдобавилось6good; эторазные выборки, гарантия LB-прироста изэтого неследует.

[Карточка](experiment.json), [идентификатор файла](DELIVERY.json), [результаты refit](output/results.json), [локальная проверка](../20260910_stack7_kd_quality_nested_r01/REPORT.md), [команда](command.txt).
