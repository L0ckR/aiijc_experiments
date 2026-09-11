# Статус single-model кампании

[Потоковая загрузка Stack7](../experiments/ensembles/reports/20260911_stack7_streaming_memory_r01/REPORT.md): **готово**; lazy Dataset для дескрипторов, ограниченная очередь мешей и JSON→таблицы. 2 memory/parity +12 independent tests PASS; real GPU warm SigLIP/DINO exact. Убраны лишние SigLIP-буферы до709 МиБ; пользовательские настройки/outputs сохранены. Нового score нет.


[Нативный ноутбук Stack7](../experiments/ensembles/reports/20260911_stack7_native_notebook_r01/RUN.md): **готов**, 78 обычных ячеек; извне только исходные данные. 12 независимых проверок PASS, вложенный протокол проверен на synthetic callbacks, реальное короткое GPU-обучение DINO/SigLIP/ConvNeXt и checkpoint replay PASS. Полный Colab91-source запуск и новый score не выполнены. Заменяет отклонённую пользователем обёртку.

[Прежняя Colab-обёртка Stack7 — заменена нативным ноутбуком выше](../experiments/ensembles/reports/20260910_stack7_colab_end_to_end_r01/RUN.md): исторический артефакт, 18 проверок PASS, raw/GPU smoke пройден. Встроен полный цикл raw→84 nested fits→7 full refits→submission. Полное обучение в Colab ещё не выполнено; исторический LB14.59367 относится к прежнему запуску, новой метрики нет.

[Уточнение роли 3D-текста](../experiments/baseline_and_other/reports/20260910_root_blind_train_review_r01/TEXT_ATTACHMENT_ADDENDUM.md): posthoc; Daisy совместим с трактовкой встроенного текста, SUPPORTER визуально отделён. Связность, назначение и самостоятельная графика различаются; без новой метрики или изменений первичной разметки.

[Личный слепой контроль root на новых train-объектах](../experiments/baseline_and_other/reports/20260910_root_blind_train_review_r01/REPORT.md): completed; quality **16 совпадений / 5 ошибок / 3 неизвестных**, Stack7 OOF20/24. Разобраны все17 неполных совпадений по11полям; собственные ошибки отделены от неоднозначных правил. Freeze и точные OOF/ID проверены. Нового score/submission нет.

[Слепой визуальный разбор test](../experiments/baseline_and_other/reports/20260910_blind_test_visual_annotation_r01/REPORT.md): completed; **340/669** спорных объектов просмотрены, AI-quality40good/280low/20unknown. На24слепых train-контролях лишние open/simple; авторазметка не продвигается. ГалереяV2 и nullableCSV сохранены;329 ещё не просмотрены.

[KD43: отрицательный LB и разбор калибровки](../experiments/ensembles/reports/20260910_stack7_kd_quality_refit_seed43_r01/LB_POSTMORTEM.md): **14.537282 (−0.056388)**. Новый CSV точно воспроизводится старым Stack7 с новым quality-рецептом; кандидат отклонён, best LB14.59367 сохранён.

[Прямой quality-порог KD](../experiments/ensembles/reports/20260910_stack7_kd_direct_quality_r01/experiment.json): completed: primarymean−.000111, итог почти нулевой; положительныевторичныеконтроли сохранены, productionrecipe не заменён.

[Новый quality-кандидат KD43](../experiments/ensembles/reports/20260910_stack7_kd_quality_refit_seed43_r01/experiment.json): completed: полный8964KD43refit, новыйCSV с6изменениямиquality; дефектыточные, независимыйforward669PASS. Локально14.303962(+.051144), posthoc seed43; **LB14.537282, −0.056388 к Stack7: кандидат отклонён**.

[Quality-добавка KD с точными дефектами Stack7](../experiments/ensembles/reports/20260910_stack7_kd_quality_nested_r01/experiment.json): completed: mean14.219565 нижеStack7; seed43posthoc14.303962(+.051144) ивсе3outerположительны; независимыйаудитPASS.

## Сборка лучшего доступного submission — 10.09.2026

[20260910_best_available_submission_r01](../experiments/ensembles/reports/20260910_best_available_submission_r01/experiment.json): completed. Все10 фиксированных дефектных добавок ухудшают actual Stack7; full11 KD даёт слабый плюс с CI через0, adapted ниже original. Независимый численный аудит PASS. Выдан побайтово точный повторный экспорт полного Stack7, ранее получившего LB14.59367; нового LB или новой модели нет.


[Выбор эксперта quality](../experiments/ensembles/reports/20260910_conditional_expert_router_r01/REPORT.md):18fits и независимый replay завершены. Context-hard13.825059/13.798679 противStack714.252818; контекст улучшает выбор по прогнозам на+.172069/+.152774, но все шестьouter/seed нижеStack7. Частичный сигнал сохранён, productionнеизменён.

[Кадрирование компонент](../experiments/geometry/reports/20260910_component_relations_own_sphere_resource_r03/REPORT.md): resource16 завершён; почти невидимые группы33→1 из89, общие рендеры и геометрические отношения сохранены точно. Прирост классификации пока не измерен.

[Общие ошибки семи моделей](../experiments/baseline_and_other/reports/20260910_seven_source_error_overlap_r01/REPORT.md): на всех8964 outer-held у638/801 quality-ошибок есть правильный ответ источника, у163 все7 ошибаются. Ограниченный oracle18.369965 использует истинные метки и не является моделью или новым score.

## Новые проверки — 10.09.2026

[DINO dense depth](../experiments/dino/reports/20260910_dino_dense_depth_screen_r01/experiment.json): зарегистрировано сравнение последних 4 и всех 12 блоков, seeds 42/43, общий train-only warm head, фиксированные 3 эпохи. Предварительный аудит пройден; обучение на локальной GPU запущено. Первая пара seed42:13.004630→12.900769 (−0.103861), defects +0.158689 балла, quality −0.262549. Seed43 обучается; решение до окончания пары не принято.

[Все треугольники](../experiments/geometry/reports/20260910_full_triangle_screen_r01/experiment.json): CPU-извлечение 3074×127 признаков завершено за 611.49 с; все 1428 небольших мешей воспроизводят canonical-контроль точно. Два CatBoost завершены:11.874509/12.055390; Δ к raw-v2 −0.528697/−0.023085, к canonical −0.042938/+0.151911. Ветка не продвигается; положительный вклад дефектов относительно canonical сохранён в отчёте.

## Классификация после канонизации — 10.09.2026

[20260910_stat_canonical_screen_r01](../experiments/geometry/reports/20260910_stat_canonical_screen_r01/REPORT.md): completed/rejected, full3074features+4fits. Raw-v2→canonical-v2 **12.403206→11.917447 (−0.485760)** и **12.078475→11.903479 (−0.174996)**; quality и defectsF1 ниже, no promotion. Инвариантность признаков на16перестановках подтверждена; точныевеса/рецепты/метрики проверены отдельно.

Компонентный resource16 выявил storage-seams (424634→1 компонент после exactweld), overflow до60%площади; рендер89групп показал33группы<0.1%кадра. Перед semantic head нужны видимые изображения каждой группы и explicitoverflow. Это данные для следующей проверки, не score.

## Геометрическая устойчивость и карты рёбер — 10.09.2026

[Геометрический аудит](../experiments/geometry/reports/20260909_geometry_signal_validation_r01/experiment.json): на16 крупных мешах перестановка vertex/face rows меняет frozen stat-family вероятности (макс. artifacts0.4652, quality0.1398). Исправленная координатная канонизация r03 даёт bit-exact признаки16/16; это проверка устойчивости, без измеренного score. У близкой пары найдено полное координатное сопоставление124983классов, но топологическая идентичность остаётся неподтверждённой.

[Рендер карт рёбер](../experiments/geometry/reports/20260909_localized_edges_screen_render_r01/experiment.json) завершён3074/3074, все контрольные normal views точные. [DINO paired heads](../experiments/dino/reports/20260910_localized_edge_dino_screen_r01/REPORT.md): четыре fit завершены, Δ+0.031421/−0.057262, оба CI через0. [Отказ от skew/kurtosis](../experiments/tabular/reports/20260910_stat_tail_moment_ablation_r01/REPORT.md): четыре CatBoost завершены, Δ−0.015276/−0.383044. Обе ветки не продвинуты; новый подтверждённый прирост не получен.

## Анализ данных после full refit — 09.09.2026

Лучший сообщённый пользователем LB — **14.59367**, +0.010599 к прежнему лучшему. [Полный refit и идентификатор CSV](../experiments/ensembles/reports/20260909_stack7_full_refit_r01/leaderboard_result.json).

[20260909_post_refit_data_analysis_r01](../experiments/baseline_and_other/reports/20260909_post_refit_data_analysis_r01/experiment.json) — **historical / completed**, четыре параллельные ветки. На frozen nested-OOF8964: 467 quality FP и334 FN; у268 из363 singleton FP одновременно пропущен истинный дефект. Hard-OR ухудшает score на0.371208. Три quality-головы с7logits+raw87geometry: **−0.116919 / −0.068130 / −0.119523** к текущему стеку, все отклонены. Исправленные ассоциации noisy/регулярности треугольников и визуальный аудит выявили направления проверки входной информации; одна почти одинаковая пара мешей имеет разные дефектные метки, топологическая идентичность не доказана. [Разбор и дальнейшие проверки](../experiments/baseline_and_other/reports/20260909_post_refit_data_analysis_r01/REPORT.md), [ANALYSIS.md](../ANALYSIS.md). Нового кандидата с подтверждённым приростом этот запуск не дал.

## Итог nested-стека семи источников — 09.09.2026

[Все84 обучения завершены](../experiments/ensembles/reports/20260908_nested_seven_producers_r02/FINAL_RESULTS.md). На8964 outer-held: fixed blend3 **13.671408**, stack3 **13.842832**, stack7 **14.252818**. Stack7 даёт **+0.581410** к бленду и **+0.409986** к стеку3; общая дельта положительна во всех3outer. Вклад quality +0.310202, defects +0.271208. Условный95%CI для stack7−blend3 [+0.410369;+0.731832]. AP-replay точный. Последующий полный refit завершён и получил LB14.59367; локальные дельты относятся к matched baseline этого nested-прогона.

## Закрытие оставшихся пунктов аудита по возрастанию стоимости (2026-09-08)

Текущий запрос: выполнить оставшиеся проверки. Подготовка долгих GPU/Colab этапов ведётся параллельно; каждый запуск получает отдельную регистрацию до выполнения.

| Пункт | Статус и результат |
|---|---|
| [26 геометрических признаков](../experiments/geometry/reports/20260908_geometry_v2_matched_head_r02/results.json) | Completed: +0.471936/+0.179098 к oldglobal на двух seed; оба CI пересекают ноль. |
| [Исторический стек 3/7](../experiments/ensembles/reports/20260908_strong_complementarity_r03/results.json) | Completed: метамодели переобучены, 7-vs-3 +0.148939/+0.154858; исторические producers не nested. |
| [Новый nested-стек и quality](../experiments/ensembles/reports/20260908_outer_nested_stack_quality_r02/results.json) | Completed: все supervised fits изолированы от cal/held; same-label +0.152063, quality-only альтернативы хуже. |
| [Обучение и TTA отражений](../experiments/image_backbones/reports/20260908_convnext_reflection_continuation_r02/COMBINED_RESULTS.md) | Completed: 6 моделей, 18 сочетаний; foreground-vs-legacy −0.315657/+0.189664, устойчивого выигрыша нет. |
| [Spatial+global frozen/LoRA](../experiments/siglip/reports/20260908_siglip_spatial_adaptation_screen_r01/experiment.json) | Completed: +0.277211/−0.067811, quality AP ниже на обоих seed; общего устойчивого выигрыша нет. |
| [Полная геометрия v2](../experiments/geometry/reports/20260908_mesh_geometry_v2_all_r02/experiment.json) и [global-area](../experiments/geometry/reports/20260908_stat_global_area_all_r01/experiment.json) | Completed: оба cache9633 готовы; 18 OOF fits и6 full8964 fits. Quality geom2/global: +0.014122/+0.016296 к production; дефекты хуже, оба CI через0. |
| [Полный Colab replay](../experiments/ensembles/reports/20260908_stat10_colab_execution_r01/experiment.json) | Raw features669 PASS в реальном Colab; DINO fallback исправлен. Локальный raw replay669 дал точные три component CSV и submission. Colab VM потеряна; повторная T4-заявка503, L4/defaultGPU400. Dedicated r03 bootstrap/launcher проверены, remote CSV gate открыт: нет GPU-сессии. |

[Локальный replay с зависимостями Colab](../experiments/ensembles/reports/20260908_stat10_local_pinned_recovery_r03/results.json) **завершён**: RTX4070, Torch2.11/cu128,669объектов за75.20с,0изменённых ячеек и точныйCSV. Программная переносимость проверена; remoteGPU всё ещё не проверена. ВероятностиDINO/SigLIP слегка отличаются от2.14, итоговые ответы — точные.

[Два новых quality-only CSV](../experiments/ensembles/reports/20260908_geometry_quality_candidates_submission_r01/experiment.json) готовы после полного8964 refit: geom2 меняет7 quality-ячеек, global-area4; дефекты точно сохранены. [Локальный raw replay](../experiments/ensembles/reports/20260908_stat10_local_raw_recovery_r01/results.json) воспроизвёл лучший submission побайтово за72.83с после проверок входов.

Матрица замечаний и границы закрытия — [AUDIT_CLOSURE.md](../experiments/baseline_and_other/reports/20260908_shared_audit_review_r01/AUDIT_CLOSURE.md). Лучший подтверждённый LB не изменён: 14.583071.


## Исправление геометрии и воспроизводимости (2026-09-08)

Все перечисленные запуски завершены. Обучение новых признаков не меняло готовые submissions. Разбор — в [ANALYSIS.md](../ANALYSIS.md).

| Эксперимент | Результат / решение |
|---|---|
| [Global-area matched head](../experiments/tabular/reports/20260908_stat_global_area_matched_head_r01/experiment.json) | 6 fits: исправленные local против старых **+0.259662/+0.110932**; оба CI через ноль. Против no-local +0.578952/−0.022466. Quality/lowpoly выросли, общий defect F1 ниже. Ветка сохранена, в production не продвинута; независимый replay PASS. |
| [Global-area cache3074](../experiments/geometry/reports/20260908_stat_global_area_screen_features_r01/experiment.json) | 3074×487 за239.45с; known16 exact, 1646 face-capped. Small-mesh roundoff исключён из head-контроля копированием старых local. |
| [Global-area resource16](../experiments/geometry/reports/20260908_stat_global_area_resource_r01/experiment.json) | 16×487 за1.23с; nonlocal exact, отдельно измерена малая разница local из-за арифметики. Без score. |
| [Geometry v2 cache3074](../experiments/geometry/reports/20260908_mesh_geometry_v2_screen_r01/experiment.json) | 3074×26 за645.90с; full topology3001, closed-oriented-volume674, known16 exact. Недоступность обозначена явно. Парное обучение и recovery теперь завершены, см. выше. |
| [Geometry v2 resource16](../experiments/geometry/reports/20260908_mesh_geometry_v2_resource_r01/experiment.json) | Полная площадь/топология, замкнутость и ориентация: 16 реальных мешей; синтетические куб, тор, открытые и неманифолдные случаи. |
| [Foreground reflection replay](../experiments/baseline_and_other/reports/20260908_foreground_reflection_replay_r01/experiment.json) | 96 видов: legacy меняет1121751 пиксель фона, исправление0; train/TTA ошибка≤2.38e-7. Без GPU-обучения и score. |

## Новый бленд, полный refit и аудит замечаний (2026-09-08)

Лучший подтверждённый LB остаётся **14.583071**. Новый [submission.csv](../experiments/ensembles/reports/20260908_production_new_signals_blend_r02/submission.csv) — кандидат с небольшим локальным улучшением, без подтверждения на LB. Полный разбор и приоритеты — [ANALYSIS.md](../ANALYSIS.md).

| Эксперимент | Исполнение | Результат / решение |
|---|---|---|
| [20260908_production_new_signals_blend_r02](../experiments/ensembles/reports/20260908_production_new_signals_blend_r02/experiment.json) | completed | PAQA quality-only 14.389713 → 14.420484; Δ+0.030771, CI[−0.104471;0.165696]. Четыре quality-ячейки, дефекты точные. Full refit и независимый аудит PASS. |
| [20260908_complementarity_baseline_replay_r02](../experiments/ensembles/reports/20260908_complementarity_baseline_replay_r02/experiment.json) | completed | Legacy comparator:16/106 quality-ответов и Δ−0.012150/−0.028173. Положительный 7-vs-3 +0.148939/+0.154858 сохранён; сравнение описательное. |
| [20260908_shared_audit_review_r01](../experiments/baseline_and_other/reports/20260908_shared_audit_review_r01/experiment.json) | completed | Все замечания ссылки сопоставлены с исходниками; legacy CLI, входные схемы и preflight исправлены; sampler/topology/flip-проверки завершены выше. Augmentation и spatial ablations завершены; raw Colab replay требует восстановления после потери сессии. |
| [20260908_new_signal_oof_refit_r01](../experiments/ensembles/reports/20260908_new_signal_oof_refit_r01/experiment.json) | completed | Surface:8 новых fits за59.13с, объединены20 OOF/full fits. Все train/held IDs, train-only scalers, Unicode и base parity проверены. |
| [20260908_zero_paqa_oof_refit_r01](../experiments/ensembles/reports/20260908_zero_paqa_oof_refit_r01/experiment.json) | completed | PAQA+zero40:12 fits за129.62с, три OOF-фолда и full8964; независимый replay PASS. |
| [20260908_paqa_all_features_r01](../experiments/geometry/reports/20260908_paqa_all_features_r01/experiment.json) | completed | PAQA train8964/test669;6077 reuse+3556 новых, label-blind, feature extraction382.85с без startup. |
| [20260908_surface_boundary_all_features_r02](../experiments/geometry/reports/20260908_surface_boundary_all_features_r02/experiment.json) | completed | 9633×40 за1605.60с; известные16 recompute и3074 reuse побитово точные. |
| [20260908_fixed_test_geometry_replay_resource_r01](../experiments/geometry/reports/20260908_fixed_test_geometry_replay_resource_r01/experiment.json) | completed | Test669 g766 по сохранённому преобразованию; известные3074 побитово точные, без новых fitted параметров. |
| [20260908_production_new_signals_blend_r01](../experiments/ensembles/reports/20260908_production_new_signals_blend_r01/experiment.json) | failed | Ошибка JSON Path-key после CSV; исходные файлы сохранены и побитово совпали с исправленным r02. |
| [20260908_complementarity_baseline_replay_r01](../experiments/ensembles/reports/20260908_complementarity_baseline_replay_r01/experiment.json) | failed | Ошибка mkdir заранее зарегистрированного каталога; до записи результатов. Исправление только output handling в r02. |
| [20260908_surface_boundary_all_features_r01](../experiments/geometry/reports/20260908_surface_boundary_all_features_r01/experiment.json) | failed | Ошибочный путь test.csv; остановка до мешей, исправлен отдельно в r02. |

## Результаты текущего цикла (2026-09-07)

Новые проверки PAQA, 12 ракурсов и поверхностной сетки; измеренные дельты относятся к фиксированному development screen, если не указано другое. Лучший сообщённый LB остаётся **14,583071**. Разбор и ограничения — в [ANALYSIS.md](../ANALYSIS.md).

| Эксперимент | Состояние / исполнение | Измерение и решение |
|---|---|---|
| [20260907_paqa_quality_fold0_r01](../experiments/ensembles/reports/20260907_paqa_quality_fold0_r01/experiment.json) | historical / completed | Original fold0: Δ +0,047552 / +0,094478; дефекты точные. Оба CI через ноль, raw quality AP ниже. Небольшой положительный рецепт сохранён, без promotion. |
| [20260907_paqa_fold0_features_r01](../experiments/geometry/reports/20260907_paqa_fold0_features_r01/experiment.json) | historical / completed | PAQA для 3003 дополнительных объектов за 245,98 с, пик 0,342 GiB; фиксированные веса, без меток, replay PASS в заданных допусках. |
| [20260907_paqa_quality_replay_gate_r01](../experiments/ensembles/reports/20260907_paqa_quality_replay_gate_r01/experiment.json) | historical / completed | PASS: вероятности известных 1021 объектов, калибровки и бинарные ответы воспроизведены точно; LR-голова сохранена. |
| [20260907_3d_paqa_features_r01](../experiments/ensembles/reports/20260907_3d_paqa_features_r01/experiment.json) | historical / completed | PAQA518+LR: 10,102831 отдельно. Добавка 10% только в quality: Δ +0,023411 / +0,141700; оба CI через ноль. Сохраняем для проверки переноса. |
| [20260907_surface_boundary_head_r01](../experiments/geometry/reports/20260907_surface_boundary_head_r01/experiment.json) | historical / completed | Matched zero40 / surface40: Δ +0,107992 / +0,007378; quality AP +0,007730 / +0,003754. Оба CI через ноль; ветка сохранена. |
| [20260907_dino_twelve_view_experts_r01](../experiments/ensembles/reports/20260907_dino_twelve_view_experts_r01/experiment.json) | historical / completed | Posthoc 10% abstract / noisy: пять из шести дельт отрицательны; совместно −0,011933 / −0,004026. Quality сохранён точно. |
| [20260907_dino_twelve_view_screen_r01](../experiments/image_backbones/reports/20260907_dino_twelve_view_screen_r01/experiment.json) | historical / completed | Matched DINO 6→12: Δ −0,336685 / +0,180761. Устойчивого общего выигрыша нет; независимый аудит PASS. |
| [20260907_surface_boundary_features_r01](../experiments/geometry/reports/20260907_surface_boundary_features_r01/experiment.json) | historical / completed | 3074 × 40 признаков, 466,45 с. Конечные значения, raw/welded, train-only описательный анализ. |
| [20260907_surface_boundary_fast_resource_r02](../experiments/geometry/reports/20260907_surface_boundary_fast_resource_r02/experiment.json) | historical / completed | 16 × 40 за 5,71 с; ускоренная версия побитово совпала с исходной. |
| [20260907_surface_boundary_resource_r01](../experiments/geometry/reports/20260907_surface_boundary_resource_r01/experiment.json) | historical / completed | 16 × 40 за 19,78 с; контуры границ, ориентация рёбер, доли площади оболочек. Без score. |
| [20260907_dino_twelve_view_features_r01](../experiments/image_backbones/reports/20260907_dino_twelve_view_features_r01/experiment.json) | historical / completed | 3074 × 12 × 2048, 376,53 с; первые 16 наборов побитово совпали с ресурсной проверкой. |
| [20260907_dino_twelve_view_features_resource_r01](../experiments/image_backbones/reports/20260907_dino_twelve_view_features_resource_r01/experiment.json) | historical / completed | DINO-L/336: 16 × 12 видов за 2,44 с, пик 1,37 GiB. Без score. |
| [20260907_dino_twelve_view_render_r01](../experiments/image_backbones/reports/20260907_dino_twelve_view_render_r01/experiment.json) | historical / completed | 36 888 новых рендеров за 310,22 с; шесть основных и шесть диагональных камер. |
| [20260907_dino_twelve_view_resource_r01](../experiments/image_backbones/reports/20260907_dino_twelve_view_resource_r01/experiment.json) | historical / completed | Рендер 16 мешей за 7,66 с; нативный rasterizer проверен против Python-reference. |
| [20260907_3d_paqa_screen_features_r03](../experiments/geometry/reports/20260907_3d_paqa_screen_features_r03/experiment.json) | historical / completed | 3074 × (512+6), 598,83 с, пик 0,419 GiB. Явный эмпирический численный допуск; детерминизм не доказан. |
| [20260907_3d_paqa_native_resource_r02](../experiments/geometry/reports/20260907_3d_paqa_native_resource_r02/experiment.json) | historical / failed | Native sparse convolution и TF32 off не обеспечили межпроцессный допуск 1e-5. Причина дрейфа не установлена. |
| [20260907_3d_paqa_crossprocess_audit_r01](../experiments/geometry/reports/20260907_3d_paqa_crossprocess_audit_r01/experiment.json) | historical / completed | Четыре свежих процесса: входы точные, embeddings расходятся примерно на 0,0012. Диагностика без меток. |
| [20260907_3d_paqa_screen_features_r01](../experiments/geometry/reports/20260907_3d_paqa_screen_features_r01/experiment.json) | historical / failed | Строгий replay 1e-5 остановил запуск до новых объектов; расхождение 0,00103. Сохранён отдельно от r03. |
| [20260907_3d_paqa_runtime_resource_r01](../experiments/geometry/reports/20260907_3d_paqa_runtime_resource_r01/experiment.json) | historical / completed | Strict checkpoint load, preprocessing parity; 16 объектов за 17,76 с, пик 245 MiB. Без score. |

[20260907_3d_quality_hf_candidate_audit_r01](../experiments/geometry/reports/20260907_3d_quality_hf_candidate_audit_r01/experiment.json) **historical/completed**: проверены 5 публичных моделей; выбран 3D-PAQA 38.9M для следующего опыта, общий свежий VLM — LFM2.5-VL-3B (12 августа). Без загрузки весов/inference/score.

[20260907_qwen3vl4b_defects_production_fold0_r01](../experiments/ensembles/reports/20260907_qwen3vl4b_defects_production_fold0_r01/experiment.json) **historical/completed**: 10% Qwen3 для abstract/set дали **−.014453/−.010670** к production; обе отдельные метки также отрицательны. Quality точный, новые пороги fit-only, original fold0 development. No promotion.

[20260907_qwen3vl4b_fold0_features_r01](../experiments/image_backbones/reports/20260907_qwen3vl4b_fold0_features_r01/experiment.json) **historical/completed**: Qwen3 fold0, 3003 объекта; known16 features и known1521 head probabilities совпали точно. Label-blind inference готов, оценка вынесена отдельно.

[20260907_qwen3vl4b_fold0_head_replay_r01](../experiments/image_backbones/reports/20260907_qwen3vl4b_fold0_head_replay_r01/experiment.json) **historical/completed**: Qwen3 fold0, 3003 объекта; known16 features и known1521 head probabilities совпали точно. Label-blind inference готов, оценка вынесена отдельно.

[20260907_normal_diffusion_response_screen_r02](../experiments/geometry/reports/20260907_normal_diffusion_response_screen_r02/experiment.json) **historical/completed**: 48 признаков реакции нормалей на сглаживание; response против raw Δ +.032195/−.018881, quality AP снизился в обоих seeds. Устойчивого общего прироста нет.

[20260907_neargood_separate_quality_submission_r01](../experiments/ensembles/reports/20260907_neargood_separate_quality_submission_r01/experiment.json) **historical/completed**: два CSV669rows audited, full174cells139objects; quality-only35cells, defects exact best. LB unknown; matched fold1 не подтвердил улучшение этой ветки.

[20260907_normal_diffusion_response_screen_r01](../experiments/geometry/reports/20260907_normal_diffusion_response_screen_r01/experiment.json) **historical/failed**: исходные PNG1536×1024, неверное предположение384×256 остановило запуск до cache/models; source сохранён.

[20260907_neargood_quality_block_audit_fold2_r01](../experiments/ensembles/reports/20260907_neargood_quality_block_audit_fold2_r01/experiment.json) **historical/completed**: coupled +.176904 exact; separate 14.338876→14.587556, Δ+.248680; conditionalCI[.055642,.439864]. Epoch2-vs-1 caveat; audit PASS.

[20260907_neargood_matched_fold1_comparison_r01](../experiments/ensembles/reports/20260907_neargood_matched_fold1_comparison_r01/experiment.json) **historical/completed**: matched standalone Δ+.047268; coupled+.045131; production-separate **−.008014**, CI[−.087598,.071180]. Положительный fold2 не подтвердился; no promotion.

[20260907_neargood_matched_fold1_r01](../experiments/siglip/reports/20260907_neargood_matched_fold1_r01/experiment.json) **historical/completed**: оба сопоставимых обучения по одной эпохе завершены; 5999 train / 2965 held, 541.4/540.8 с на обучение. Оценка с раздельной калибровкой записывается отдельно.

[20260907_qwen3vl4b_catboost_screen_r02](../experiments/tabular/reports/20260907_qwen3vl4b_catboost_screen_r02/experiment.json) **historical/completed**: exact old controls; Qwen3 12.367707/12.423723 vs Qwen2 12.795797/12.939533, Δ−.428090/−.515811.

[20260907_qwen3vl4b_semantic_head_screen_r01](../experiments/image_backbones/reports/20260907_qwen3vl4b_semantic_head_screen_r01/experiment.json) **historical/completed**: conditioned vs zero −.239624/−.027339; abstract/set positive versus selectedSig, posthoc only. Independent audit PASS.

[20260907_paired_siglip_quality_screen_r01](../experiments/ensembles/reports/20260907_paired_siglip_quality_screen_r01/experiment.json) **historical/completed**: semantic-minus-BCE+.046594/+.040891; semantic-minus-random+.023377/+.061750, но qualityAP ниже обоихконтролей. Vs originalwarm−.150685/−.020042; gateнепройден, visualscaleupневыбран.

[Pair resource r02](../experiments/siglip/reports/20260907_siglip_semantic_pair_resource_r02/experiment.json) **historical/completed**:389train-onlypairs134lowpoly/255simple,234eligiblegood; unitnorm and cosinerangeguardsPASS. r01 INVALID.

[20260907_qwen3vl4b_catboost_screen_r01](../experiments/tabular/reports/20260907_qwen3vl4b_catboost_screen_r01/experiment.json) **historical/interrupted**: выбран старый six-image Qwen2 cache вместо contact sheet; остановлен до Qwen3, исходные artifacts сохранены; correctr02 ниже.
[20260907_siglip_semantic_pair_resource_r01](../experiments/siglip/reports/20260907_siglip_semantic_pair_resource_r01/experiment.json) **rejected/completed INVALID**: cosine normalization была пропущена; исходный код и ошибочные pairs сохранены, использовать r02.

[20260907_qwen3vl4b_semantic_features_r01](../experiments/image_backbones/reports/20260907_qwen3vl4b_semantic_features_r01/experiment.json) **historical/completed**:3074×3×2560,514.87с,known16 exact,peak8.39GiB; label-blind cache complete.

[20260907_qwen3vl4b_resource_r01](../experiments/image_backbones/reports/20260907_qwen3vl4b_resource_r01/experiment.json) **historical/completed**:16train PASS, exactrepeat0,60.26с,peak8.39GiB; только resourcegate.
[20260907_full_oof_refit_repair_r01](../experiments/ensembles/reports/20260907_full_oof_refit_repair_r01/experiment.json) **historical/completed**: pooled fixed no-reconciliation control14.419716. Same-label LR full Δ−.116163, defect-only+.013135; ExtraTrees full−.063731/−.115608, defect-only−.006291/−.011045. Нет устойчивого прироста по folds; это development meta-OOF, не exact production replay.
[20260907_quality_data_priority_audit_r01](../experiments/baseline_and_other/reports/20260907_quality_data_priority_audit_r01/experiment.json) **historical/completed**: production TP/FP/FN369/187/88; solelowpoly45+simple44 дают89/187qualityFP. 17,928PNG/NPZ файлов:0exactduplicategroups; no candidatefit.

[Аудит старых источников и кандидатов](../experiments/ensembles/reports/20260907_production_text_softblend_r01/source_version_audit.md), [12 веток экспертов](../experiments/ensembles/reports/20260907_production_text_softblend_r01/retrospective_expert_audit.md): доказанной случайной stale-source ошибки нет. Старые DINO counterfactuals переносили прежнюю калибровку/метамодель; контроль strong_complementarity_r01 исправлен в r02. Defects-only Stack7 файл проверен: 121 defect-ячейка, quality exact. [Независимая проверка новых весов](../experiments/ensembles/reports/20260907_production_defect_f1_weights_r01/audit.md) прошла.

[Веса по конкурсному F1](../experiments/ensembles/reports/20260907_production_defect_f1_weights_r01/experiment.json) **historical/completed**: zero replay и quality exact; learned simplex3 Δ−.063353, с text42/43 −.059418/−.054806. Все три условных CI ниже 0; сетка не уточнялась. 48 наборов коэффициентов и порогов сохранены.

[Обучаемые веса для каждого дефекта](../experiments/ensembles/reports/20260907_production_defect_learned_weights_r01/experiment.json) **historical/completed**: новые per-label BCE weights + thresholds fit-only; simplex3 Δ−.034327, с text42/43 −.031427/−.048600. Quality exact, zero replay PASS, все CI включают 0. Четыре synthetic теста включают проверку градиента.

[Добавка text probabilities к production](../experiments/ensembles/reports/20260907_production_text_softblend_r01/experiment.json) **historical/completed**: zero production replay exact; три метки вместе .10 дают −.016127/−.004010, .25 дают −.020410/−.027654. Set отдельно с .10 даёт +.005380 на обоих seeds, CI включают 0; ветка сохраняется для проверки.

[Расширенная проверка трёх defect experts](../experiments/ensembles/reports/20260907_siglip_text_defect_holdout_r01/experiment.json) **historical/completed**: quality exact. Set к отдельной голове +.003059/+.006365; production binary replacements все отрицательны, union −.114243/−.111843. Вывод относится к фиксированной замене, не к заново обученному probability blend. Независимый audit PASS.

[Точное восстановление голов, r03](../experiments/siglip/reports/20260907_siglip_selected_unseen_replay_gate_r03/experiment.json) **historical/completed, PASS**: исходный training loop восстановил probabilities и binaries обоих seeds точно, maxabs 0. Checkpoints сохранены после gate; новые labels не читались.

[Диагностика исходной головы, r02](../experiments/siglip/reports/20260907_siglip_selected_unseen_replay_gate_r02/experiment.json) **historical/completed**: изменение inference batches даёт только 2.98e-8, расхождение с исторической моделью остаётся .002219796. Оно присутствует на train/calibration/screen; причиной не является нарезка inference. Score не измерялся.

[Проверка текстовых голов на известных объектах](../experiments/siglip/reports/20260907_text_head_known_replay_r01/experiment.json) **historical/completed, PASS**: semantic maxabs 0; raw errors seeds42/43 — 5.96e-8/2.98e-8, calibration и screen binaries совпали точно. Новые labels не читались.

[Восстановление selected SigLIP для расширенной проверки, r01](../experiments/siglip/reports/20260907_siglip_selected_unseen_replay_gate_r01/experiment.json) **historical/failed**: saved warm42 отличается от исторических probabilities на maxabs .002219796 при допуске .000001. Проверка остановлена до сохранения weights и оценки новых объектов. Это ошибка воспроизведения, а не измеренная деградация модели.

[Geometry replay для расширенной проверки экспертов](../experiments/geometry/reports/20260907_fixed_geometry_replay_resource_r01/experiment.json) **historical/completed**: strict exact replay3074,maxabs0; features8964,включая5890additionalIDs, finite; новые labels не читались, score отсутствует.

[SigLIP text defect-only experts](../experiments/ensembles/reports/20260907_siglip_text_defect_experts_r01/README.md) **historical/completed**: quality exact; full replacementΔ−.119707/+.089727, weight.25−.073812/+.032011, cal-selected labels−.065557/+.089376. Whole blocks нестабильны. Отдельно сохраняемposthoc `set` с весом.25 (+.006304/+.006048 иAP+), `noisy` с1 (+.005275/+.028890), `partial` с1 (+.002804/+.001386) для расширенной проверки.

[Near-good fixed-blend exploratory export](../experiments/ensembles/reports/20260907_neargood_fixed_blend_submission_r01/README.md) **historical/completed**:669rows valid, SHA23db05dc…c16f5;164changedcellsincl25quality. Это отдельный exploratory full blend, не text-defect-only; LB неизвестен. Историческая локальная+.176904 имеетCIчерез0.

[SigLIP aligned text prototypes](../experiments/siglip/reports/20260907_siglip_aligned_text_prior_screen_r01/experiment.json) **historical/completed**: matching96views cosine≥.999964; actual CPU43.17с. Text13.470789/13.375953 против zero13.569590/13.564914; Δ **−.098802/−.188961**. Primary text-versus-random+.340999/−.068381; quality AP ниже обоих контролей. Небольшой рост defect contribution+.022435/+.027951 сохранён, весь рецепт не продвигается.

[Qwen с шестью отдельными ракурсами](../experiments/image_backbones/reports/20260907_vlm_multiview_semantic_features_r01/README.md) **historical/completed**:3074 объекта за901.39с, peak4.906GiB. [CatBoost screen](../experiments/tabular/reports/20260907_vlm_multiview_catboost_screen_r01/experiment.json) completed189.44с:12.436591/12.653323 против прежней склейки12.795797/12.939533, Δ **−.359206/−.286211**. Geometry controls совпали точно; шесть отдельных images не продвигаются.

[SigLIP visual LoRA с accumulation64](../experiments/siglip/reports/20260907_siglip_visual_lora_acc64_r02/README.md) **historical/completed**, 793.78 с: warm **13.669082**, last4 **13.400992**, all27 **13.451164**. Режим с25 вместо389 обновлений за эпоху не улучшил исходную модель; gate не пройден.

[CPU режим обновлений, corrected r02](../experiments/siglip/reports/20260907_siglip_head_update_regime_cpu_r02/experiment.json) completed: accumulation64 лучше4 на+.184566/+.091865, но относительно warm даёт лишь+.028812/−.053188. Все direct CI включают0. r01 сохранён с оговоркой: warm43 повторял одну перестановку вместо исходного epochwise shuffle; r02 это исправляет.

[Visual LoRA SigLIP](../experiments/siglip/reports/20260907_siglip_visual_lora_depth_r01/README.md) **historical/completed**, 794.08 с: frozen image-path **13.669082**, last4 **13.547402**, all27 **13.325482**. Заранее заданный критерий +.15 не пройден; seed43 не запускается. Cached CPU diagnostic **13.625639** не подменяет image-path контроль. [Head-only контроль](../experiments/siglip/reports/20260907_siglip_visual_lora_head_control_r01/README.md) completed за278.97с: **13.530833**, exact warm replay. Дополнительная эпоха головы снижает score на.138249, но all27 хуже и этого контроля на.205351.

[DINO-L с регистрами, visual LoRA](../experiments/dino/reports/20260907_dino_lreg_visual_lora_depth_r01/README.md) **historical/completed**,587.67с: warm13.321819, last4 12.615855, all24 12.732949; gate не пройден. Две попытки Colab T4 вернули HTTP503 и0VM; вторая17:40:32МСК. Причина квоты не установлена.

| Завершённая проверка | Результат на seeds 42/43 | Решение |
|---|---|---|
| [FP32 answer projection](../experiments/image_backbones/reports/20260907_vlm_projection_precision_r01/README.md) | 9.644945/9.564143 → 9.700038/9.476405 | Вернула разрешение вероятностей и повысила quality AP, устойчивого F1-прироста нет |
| [Raw multimodal CatBoost](../experiments/tabular/reports/20260907_multimodal_qwen_catboost_rsm_screen_r02/README.md) | SigLIP+DINO+geometry 13.235158/13.378557 → +Qwen 13.214877/13.137696 | Qwen ухудшил оба seed; r01 без rsm остановлен до score по времени |
| [Отдельный quality CatBoost](../experiments/tabular/reports/20260907_multimodal_catboost_quality_only_r01/README.md) | Qwen arm Δ +.222567/+.057471; без Qwen −.287376/−.074110 | Положительную Qwen-ветку сохраняем, но она ниже сильного frozen SigLIP |
| [Эксперт на quality disagreements](../experiments/baseline_and_other/reports/20260907_quality_disagreement_gate_dino_r01/README.md) | Gated LR −.023065/−.069069; +DINO statistics −.033786/−.054721 | Оба рецепта отклонены; все интервалы включают 0 |

[Аудит quality](../experiments/baseline_and_other/reports/20260907_quality_error_mechanisms_r01/README.md) различает два baseline. Для сохранённого r02 верхние 20% disagreement содержат 520/510 из 783/780 ошибок; +1.657591/+1.648704 — только oracle при исправлении всех этих ошибок. На отдельно переобученном quality-only LR признаки predicted defect consistency дали −.006311/+.009839, без подтверждённого улучшения.

[Qwen quality-эксперт в сильном SigLIP](../experiments/ensembles/reports/20260907_frozen_siglip_qwen_quality_blend_r01/results.json) завершён: вес .1 Δ+.081967/−.063385, вес .2 Δ−.003300/+.092562. Quality AP растёт во всех четырёх случаях, но все 95% CI score включают0; fixed recipe не выбран.

[Усреднение двух seeds до калибровки](../experiments/ensembles/reports/20260907_seed_mean_bagging_quality_dense_r01/results.json) completed: Qwen quality при.1/.2 даёт−.044182/−.088667 к mean-SigLIP13.713696; mean-top8 даёт−.106052 к mean-zero13.741878. AP слегка выше, F1 не улучшился; bagging этих экспертов не продвигается.

[Аудит dense patch pooling](../experiments/baseline_and_other/reports/20260907_dense_patch_mil_audit_r01/audit.md): supervised queries по384 пространственным tokens уже проверены. Batch32 mean+.251919 сохранён вместе с batch64 mean+.006958; это смешанное свидетельство. Отдельный [top8 patch-logit MIL](../experiments/baseline_and_other/reports/20260907_dense_top8_logit_mil_r01/README.md) completed: **+.155596/−.262872**, mean−.053638, оба CI включают0. Независимый replay пройден; рецепт не продвигается.

[Qwen-CatBoost в blend](../experiments/ensembles/reports/20260907_vlm_catboost_expert_complementarity_r01/README.md) completed: semantic4Δ+.016346/+.057396; all10Δ+.018237/+.086477, quality прежний. Все CI включают0; небольшой сигнал сохранён, продвижение не подтверждено.

[CPU CatBoost на новых Qwen-векторах](../experiments/tabular/reports/20260907_vlm_catboost_screen_r01/README.md) completed: geometry12.020793/11.700866 → geometry+4608Qwen12.795797/12.939533, meanΔ+1.006836; fixed300trees,seeds42/43, безPCA. Сильный image baseline этим не превзойдён. [Шесть отдельных VLM views](../experiments/image_backbones/reports/20260907_vlm_multiview_input_probe_r01/README.md):CPU contract8/8,те же384visualtokens;classifier не запускался.

[Аудит точности порогов](../experiments/baseline_and_other/reports/20260907_probability_threshold_exactness_r01/experiment.json):5источников,0calibration flips и0calibration Δscore; clipping не срабатывал. Midpoint-конвенция сохранена.

[SFT-эксперты в blend](../experiments/ensembles/reports/20260907_vlm_sft_expert_complementarity_r01/README.md) completed: semantic4 Δ +0.000933/+0.001510; all10 Δ −0.004538/−0.040389. Quality прежний; полезного дополнения не обнаружено.

[Packed VLM SFT](../experiments/image_backbones/reports/20260907_vlm_sft_packed_r01/README.md) completed за 35.64 мин: base **6.694428**, SFT seeds42/43 **9.644945/9.564143**. Независимый replay и 8 CPU-тестов пройдены. Этот рецепт существенно слабее сильных image-моделей; продвижение не подтверждено.

[VLM autoregressive SFT screen](../experiments/image_backbones/reports/20260907_vlm_sft_screen_r01/experiment.json) остановлен до обучения: measured inference выходит за1800sec budget. Packed независимый QA вариант запущен отдельным экспериментом; прежний запуск не имеет SFT score.

[VLM SFT r02](../experiments/image_backbones/reports/20260907_vlm_sft_feasibility_r02/experiment.json) completed: LoRA rank8,32train/16steps,16.27sec,peak4.84GB. Прирост метрики не измерялся; r01 сохранён как не прошедшая проверка cached decode.

| Проверка | Сопоставимое измерение | Решение |
|---|---|---|
| [7-source stack, исправленный контроль](../experiments/ensembles/reports/20260907_strong_complementarity_r02/README.md) | 14.279704/14.309066 → 14.479187/14.476178; +.199483/+.167111 | Два CSV готовы, LB неизвестен; epoch transfer остаётся риском |
| [Только новые дефекты](../experiments/ensembles/reports/20260907_complementarity_defects_submission_r01/README.md) | +.053968/+.063193 при фиксированном quality | Отдельный кандидат с прежним quality |
| [Near-good в фиксированном blend](../experiments/ensembles/reports/20260907_neargood_blend_comparison_r01/README.md) | +.176904 на fold2, CI включает 0 | Сохранить перспективную ветку, нужен другой fold |
| [SVM без PCA](../experiments/ensembles/reports/20260907_multikernel_svm_screen_r01/README.md) | Лучший 13.330841 < 13.625639/13.546130 | Не продвигать |
| [TRELLIS pooled](../experiments/geometry/reports/20260907_trellis_head_screen_r01/README.md) / [spatial CNN](../experiments/geometry/reports/20260907_trellis_spatialcnn_screen_r01/README.md) | Mean Δ −.161018 / −.473643 | Проверено на 3074 объектах; эти рецепты не улучшают |
| [Qwen2-VL conditioning](../experiments/image_backbones/reports/20260907_vlm_semantic_head_screen_r01/README.md) | +.169567/−.083308 к matched zero | Нет устойчивого общего выигрыша |
| [VLM semantic experts](../experiments/ensembles/reports/20260907_vlm_semantic_experts_r01/README.md) | +.060888/+.027780 к matched zero, quality фиксирован | Сохранить небольшой posthoc сигнал, нужна независимая проверка |

Запуски предыдущего цикла из таблицы завершены; отдельная новая VLM SFT проверка описана выше. Development screens, полное meta-OOF и LB — разные протоколы.

`20260907_vlm_semantic_experts_r01`: historical/completed; [карточка](../experiments/ensembles/reports/20260907_vlm_semantic_experts_r01/experiment.json).

`20260907_neargood_blend_comparison_r01`: historical/completed; [карточка](../experiments/ensembles/reports/20260907_neargood_blend_comparison_r01/experiment.json).

`20260907_vlm_linear_screen_r01`: historical/completed; [карточка](../experiments/image_backbones/reports/20260907_vlm_linear_screen_r01/experiment.json).


`20260907_complementarity_submission_r01`: historical/completed; [карточка](../experiments/ensembles/reports/20260907_complementarity_submission_r01/experiment.json).

`20260907_trellis_defect_experts_r01`: historical/completed; [карточка](../experiments/ensembles/reports/20260907_trellis_defect_experts_r01/experiment.json).

`20260907_strong_complementarity_r02`: historical/completed; [карточка](../experiments/ensembles/reports/20260907_strong_complementarity_r02/experiment.json).

`20260907_trellis_head_screen_r01`: historical/completed; [карточка](../experiments/geometry/reports/20260907_trellis_head_screen_r01/experiment.json).

`20260907_trellis_spatialcnn_screen_r01`: historical/completed; [карточка](../experiments/geometry/reports/20260907_trellis_spatialcnn_screen_r01/experiment.json).

`20260907_trellis_latent_screen_r01`: historical/completed; [карточка](../experiments/geometry/reports/20260907_trellis_latent_screen_r01/experiment.json).

`20260907_new_signal_research_r01`: historical/completed; [карточка](../experiments/baseline_and_other/reports/20260907_new_signal_research_r01/experiment.json).

`20260907_fundamental_pipeline_audit_r01`: historical/completed; [карточка](../experiments/baseline_and_other/reports/20260907_fundamental_pipeline_audit_r01/experiment.json).

`20260907_vlm_semantic_head_screen_r01`: historical/completed; [карточка](../experiments/image_backbones/reports/20260907_vlm_semantic_head_screen_r01/experiment.json).


`20260907_complementarity_defects_submission_r01`: historical/completed; [карточка](../experiments/ensembles/reports/20260907_complementarity_defects_submission_r01/experiment.json).

`20260907_vlm_semantic_features_r01`: historical/completed; [карточка](../experiments/image_backbones/reports/20260907_vlm_semantic_features_r01/experiment.json).

`20260907_multikernel_svm_screen_r01`: historical/completed; [карточка](../experiments/ensembles/reports/20260907_multikernel_svm_screen_r01/experiment.json).

`20260907_strong_complementarity_r01`: historical/completed; [карточка](../experiments/ensembles/reports/20260907_strong_complementarity_r01/experiment.json).

`20260907_trellis_local_smoke_r01`: historical/completed; [карточка](../experiments/geometry/reports/20260907_trellis_local_smoke_r01/experiment.json).


`20260907_nested_quality_hardcases_r01`: historical/completed; CPU inner-OOF teachers exclude outer fold1. Weights emphasize692/5999 rows, with mean1 separately by class. A fresh40epoch warm head uses no held-fold evaluation. [Card](../experiments/siglip/reports/20260907_nested_quality_hardcases_r01/experiment.json).

`20260907_nested_hardcase_finetune_fold1_r01`: historical/completed; crosscal13.509436 vs13.471104 control, Δ+.038332, CI[-.152222,+.238595]. Frozen warm head13.532080 is better; quality AP falls.757592→.749634. No promotion or submission. [Results and error tradeoff](../experiments/siglip/reports/20260907_nested_hardcase_finetune_fold1_r01/README.md).

`20260907_dino_patch_normality_screen_r01`: historical/completed; patch distances give mean+.019962 versus zero and+.040657 versus global references, positive both seeds; both95% intervals include zero. Keep small candidate, no large gain or submission. [Results and protocol](../experiments/dino/reports/20260907_dino_patch_normality_screen_r01/README.md).

`20260907_dino_conditional_patchmaps_screen_r01`: historical/completed; aligned maps and foreground-shuffled maps produce identical quality decisions in both seeds. Aligned versus zero maps: mean−.029976. This recipe adds no measured benefit; it does not test all possible local representations. [Results](../experiments/dino/reports/20260907_dino_conditional_patchmaps_screen_r01/results.json).

`20260907_global_normal_reference_probe_r01`: historical/completed; CPU global normal/low similarity probe, screen quality AP .589084 / AUC .890098 / F1 .590164 with cal-only threshold. Disjoint 223-good/1220-low banks. Feature-only diagnostic, no incremental score claim. [Results](../experiments/dino/reports/20260907_global_normal_reference_probe_r01/results.json).

`20260907_large_gain_strategy_audit_r01`: historical/completed; qualityFP146/FN114 on cross-calibrated3003row OOF. Recover40FN oracle+.517177; near-good weights actually1.073961 on86.23% train. New priority: semantic-conditioned dense DINO patch normality, not another pooled crop. No training or new candidate. [Audit and protocol](../experiments/baseline_and_other/reports/20260907_large_gain_strategy_audit_r01/README.md).

`20260907_dino_only_submission_r01`: historical/completed. User-requested single DINOv2 fold1 CSV, saved calibration,669 rows validated. Geometry is inside the DINO head; no external SigLIP/CatBoost blend. [Submission](../experiments/dino/reports/20260907_dino_only_submission_r01/submission_dino_only.csv).

`20260907_neargood_submission_r01`: single SigLIP near-good, без full refit. Пользовательский LB **14.2531559311**; этот single-сабмит не заменяет лучший ensemble14.583071. Прежний full-refit single SigLIP имел13.943729; сравнение разных протоколов не изолирует эффект weighting. Ветка сохранена для проверки в blend. [LB](../experiments/siglip/reports/20260907_neargood_submission_r01/leaderboard_result.json).

Физические каталоги: [experiments/README.md](../experiments/README.md). Исторические артефакты перенесены по семействам; рабочие пути текущей кампании сохранены.

**Снимок:** 2026-09-07, Europe/Moscow.  
**Цель:** найти самостоятельную модель с локальным score **>19/20**.  
**Метрика:** `10 × F1(quality) + 10 × weighted-F1(defects)`.

**Главные результаты:** лучший записанный пользовательский LB — **14.583071**, stat10 только для дефектов с quality от SigLIP+DINO 50/50. SigLIP normal reflection на development fold 0: **14.339099**; metric baseline на том же fold: **14.288070**. Fold 1 и compact screens приведены отдельно ниже: их нельзя объединять в рейтинг с fold 0. Цель >19 не подтверждена.

## Ансамбли и отправки

| Эксперимент | Локальная оценка и протокол | LB пользователя | Решение / источник |
| --- | --- | --- | --- |
| Full-refit SigLIP + DINO, 50/50 | Калибровка на fold 0; сопоставимого локального score в LB-записи нет | **14.577610** | Лучшая из записанных отправок; [CSV](../output/spreadsheet/full_refit/submission_blend.csv) |
| Full-refit SigLIP single | Сопоставимого локального score в LB-записи нет | 13.943729 | Контроль к blend; [CSV](../output/spreadsheet/full_refit/submission_single.csv) |
| ConvNeXt base + runA + runB + geometry, per-class blend | 14.535635 OOF с подбором; 14.385779 held-out calibration в stacking-протоколе | 14.447325 | [Рецепт и история](runB_blend.md), [LB](leaderboard_results.json) |
| Ранний image/geometry blend | 14.129230 local OOF | 14.123550 | [LB и идентичность CSV](leaderboard_results.json) |
| Logistic stacking, same-label | 14.454371 OOF; **14.252436** held-out calibration | — | Отклонён относительно weighted blend; [отчёт](stacking_experiment.md) |
| Logistic stacking, cross-label | 14.329567 OOF; **14.054867** held-out calibration | — | Отклонён; [результаты](stacking_experiment.json) |
| Замена geometry в neural ensemble новым stat CatBoost | 14.541131 OOF; **14.421791** held-out против 14.433264 контроля | — | Не продвигать; [сравнение](stat_features_results.md) |
| Stat CatBoost standalone full-refit | 12.827512 OOF; **12.683681** cross-calibration | 12.030957 | Отдельная модель; [результаты](stat_features_results.md) |

LB перенесён из [leaderboard_results.json](leaderboard_results.json), это пользовательские результаты, а не новый запрос к платформе. Протоколы OOF, held-out calibration и full-refit различаются.

## Живые эксперименты

| ID | Статус | Что происходит | Авторитетный источник |
| --- | --- | --- | --- |
| `single19_openshape_compact` | **rejected** | Все 4 запуска завершены. Средний full score **11.021082**, advance=false. | [финальный независимый аудит](single19_openshape_fixed4_independent_audit.json), [результаты](../models_research/single19_openshape_compact/results.json) |
| `single19_giant` | **active** | Исторический dispatch; сейчас локальные watcher/transport не подтверждены, удалённая GPU — unknown. | [watch status](single19_giant_colab_terminal_rearm_status.json), [collector status](single19_giant_collect_terminal481437_status.json) |
| `single19_eva` | **queued** | Историческая очередь после Giant; сейчас watcher не подтверждён, удалённое исполнение — unknown. | [watch status](single19_eva_colab_watch_status.json), [independent review](single19_eva_watch_independent_review.json) |

## Подготовленные T4 smoke-пакеты

Эти пакеты **не запускались**. Они намеренно не являются доказательством
качества модели и не должны стартовать вне указанного порядка.

| Порядок | Кандидат | Статус и gate | Источник |
| ---: | --- | --- | --- |
| 1 | TRELLIS SparseStructureEncoder | **prepared**, после EVA; T4, ≥4.5 GiB, strict 74 tensors, один raw 64³ voxel, 300 s. | [package](single19_trellis_colab_smoke_package/README.md) |
| 2 | TripoSG VAE encoder + quant | **prepared**, после EVA; T4, ≥9 GiB, native `torch_cluster` FPS, strict 125 tensors, efficient-SDPA only, 300 s. | [candidate](single19_triposg_candidate/README.md), [CPU gate](single19_triposg_cpu_feasibility/README.md), [package](single19_triposg_t4_smoke_package/README.md) |
| 3 | PointNeXt-S C64 v2 | **prepared**, после Giant → EVA → TRELLIS → TripoSG; shared GPU lease, native grouping, strict 96 tensors. Advancement требует положительную AP-дельту по `intersection`, `lowpoly`, `noisy`, `open`. | [audit v1](single19_pointnext_colab_package_audit/README.md), [v2 package](single19_pointnext_colab_package_v2/README.md) |
| 4 | Point-SAM ViT-L pc encoder | **prepared**, после PointNeXt-v2; T4, ≥11 GiB, author checkpoint, native torkit3d/Apex/FPS и строгий выбор 1024×256 grouping. | [candidate](single19_pointsam_candidate/README.md), [CPU gate](single19_pointsam_cpu/README.md), [package](single19_pointsam_t4_smoke_package_v2/README.md) |

## 3D-candidate gates

| Кандидат | Статус | Фактическое доказательство / ограничение |
| --- | --- | --- |
| OpenShape PointBERT | **rejected** | Все 4 запуска и независимый аудит завершены; mean full=11.021082. |
| TRELLIS | **prepared** | raw voxel feasibility пройдена; strict load пройден, CPU forward не уложился в 600 s. |
| TripoSG | **prepared** | 32 raw mesh дали повторяемый input 204800×6 за 3.58 s и 110 MiB; native FPS/forward ждут T4 smoke. |
| PointNeXt | **prepared** | CPU reference forward есть, но native `torch_cluster`/`torch_scatter` ещё не подтверждены. Только v2 соответствует текущим gates. |
| Point-SAM | **prepared** | CPU raw adapter/reference grouping на 8 целевых meshes пройдены; native FPS, Apex, strict checkpoint load и T4 peak не подтверждены. |
| Dora | **blocked** | raw sampler feasible, но pretrained/full-cache gate не разрешён из-за native environment и raw-domain риска. [policy](single19_dora_raw_policy/README.md) |
| Локальный inventory | **blocked** | нового доступного локального 3D checkpoint нет: остальные веса покрыты, заблокированы или не являются 3D encoder. [manifest](single19_new_3d_candidate_inventory_gate/manifest.json) |

## Отклонённые и исторические ветки

| Ветка | Решение | Измеренный итог |
| --- | --- | --- |
| visual geometry auxiliary | **rejected** | mean delta −0.148742; CI исключает пользу. [decision](single19_visual_geometry_aux/decision.json) |
| view MIL auxiliary | **rejected** | mean delta +0.001269, статистически/практически недостаточно. [decision](single19_view_mil_aux/decision.json) |
| quality feature adversary | **rejected** | mean delta −0.130726. [decision](single19_quality_feature_adversary/decision.json) |
| hard-error quality curriculum | **rejected** | mean delta −0.150296. [decision](single19_quality_curriculum/decision.json) |
| DINO masked-normal adaptation | **rejected** | documented mean degradation about −1.47; не продвигать. [campaign](single19_campaign.md) |
| ConvNeXt-Large | **historical** | cross-calibrated 13.968869, ниже SigLIP reference. [comparison](single19_convnext_large_comparison.json) |

## Правила интерпретации

- Не смешивать cross-calibrated score, score с порогами на тех же строках и
  leaderboard score.
- `prepared` и `blocked` не являются экспериментальными scores.
- Не перезапускать `rejected` рецепт без нового immutable протокола.
- При смене статуса обновлять эту страницу и сохранять первичный JSON/NPZ/лог
  на прежнем пути.

## Исторические запуски с сохранёнными метриками

В таблицах одна строка соответствует результату варианта/seed либо именованной метрике сравнения. Название JSON-поля сохраняется: `same_rows` и `cross_calibrated` не смешиваются. Если протокол не записан в поле, его следует читать в исходном отчёте. Наличие score не означает решение «продвигать».

<details>
<summary>CLIP — 12 записей результатов/сравнений</summary>

| Эксперимент | Вариант / seed / поле метрики | Score | Источник |
| --- | --- | ---: | --- |
| clip_l224_head | selected / seed=42 / metrics.score | 13.340505 | [JSON](clip_l224_head/results.json) |
| clip_l224_head | selected / seed=43 / metrics.score | 13.502059 | [JSON](clip_l224_head/results.json) |
| clip_l224_shaded_extra | selected / seed=44 / metrics.score | 13.695380 | [JSON](clip_l224_shaded_extra/results.json) |
| clip_l224_shaded_extra | selected / seed=45 / metrics.score | 13.664795 | [JSON](clip_l224_shaded_extra/results.json) |
| clip_l224_shaded_head | selected / seed=42 / metrics.score | 13.718538 | [JSON](clip_l224_shaded_head/results.json) |
| clip_l224_shaded_head | selected / seed=43 / metrics.score | 13.768255 | [JSON](clip_l224_shaded_head/results.json) |
| clip_l224_shaded_svm | 0 / seed=None / metrics.score | 12.502011 | [JSON](clip_l224_shaded_svm/results.json) |
| clip_l224_shaded_svm | 1 / seed=None / metrics.score | 12.768028 | [JSON](clip_l224_shaded_svm/results.json) |
| clip_l224_svm | 0 / seed=None / metrics.score | 12.082358 | [JSON](clip_l224_svm/results.json) |
| clip_l224_svm | 1 / seed=None / metrics.score | 12.317285 | [JSON](clip_l224_svm/results.json) |
| clip_shaded_expanded_head | selected / seed=42 / metrics.score | 13.735615 | [JSON](clip_shaded_expanded_head/results.json) |
| clip_shaded_expanded_head | selected / seed=43 / metrics.score | 13.820141 | [JSON](clip_shaded_expanded_head/results.json) |
| clip_shaded_wd01 | selected / seed=42 / metrics.score | 13.720487 | [JSON](clip_shaded_wd01/results.json) |
| clip_shaded_wd01 | selected / seed=43 / metrics.score | 13.704266 | [JSON](clip_shaded_wd01/results.json) |
| clip_shaded_wd1 | selected / seed=42 / metrics.score | 13.724155 | [JSON](clip_shaded_wd1/results.json) |
| clip_shaded_wd1 | selected / seed=43 / metrics.score | 13.757262 | [JSON](clip_shaded_wd1/results.json) |
| clip_shaded12_epoch1_comparison | results.baseline.cross_calibrated.score | 14.163815 | [JSON](clip_shaded12_epoch1_comparison.json) |
| clip_shaded12_epoch1_comparison | results.baseline.same_rows_tuned.score | 14.382990 | [JSON](clip_shaded12_epoch1_comparison.json) |
| clip_shaded12_epoch1_comparison | results.candidate.cross_calibrated.score | 14.159691 | [JSON](clip_shaded12_epoch1_comparison.json) |
| clip_shaded12_epoch1_comparison | results.candidate.same_rows_tuned.score | 14.301517 | [JSON](clip_shaded12_epoch1_comparison.json) |
| clip_shaded12_final_comparison | results.baseline.cross_calibrated.score | 14.163815 | [JSON](clip_shaded12_final_comparison.json) |
| clip_shaded12_final_comparison | results.baseline.same_rows_tuned.score | 14.382990 | [JSON](clip_shaded12_final_comparison.json) |
| clip_shaded12_final_comparison | results.candidate.cross_calibrated.score | 14.159691 | [JSON](clip_shaded12_final_comparison.json) |
| clip_shaded12_final_comparison | results.candidate.same_rows_tuned.score | 14.301517 | [JSON](clip_shaded12_final_comparison.json) |
| clip_shaded_head_comparison | results.baseline.cross_calibrated.score | 14.163815 | [JSON](clip_shaded_head_comparison.json) |
| clip_shaded_head_comparison | results.baseline.same_rows_tuned.score | 14.382990 | [JSON](clip_shaded_head_comparison.json) |
| clip_shaded_head_comparison | results.candidate.cross_calibrated.score | 13.869380 | [JSON](clip_shaded_head_comparison.json) |
| clip_shaded_head_comparison | results.candidate.same_rows_tuned.score | 14.095835 | [JSON](clip_shaded_head_comparison.json) |
| clip_shading_comparison | Числовой score не извлечён; смотреть источник | — | [JSON](clip_shading_comparison.json) |

</details>

<details>
<summary>SigLIP — 102 записей результатов/сравнений</summary>

| Эксперимент | Вариант / seed / поле метрики | Score | Источник |
| --- | --- | ---: | --- |
| clip_siglip_joint | selected / seed=42 / metrics.score | 13.981990 | [JSON](clip_siglip_joint/results.json) |
| clip_siglip_joint | selected / seed=43 / metrics.score | 13.402273 | [JSON](clip_siglip_joint/results.json) |
| clip_siglip_joint_control | selected / seed=42 / metrics.score | 13.730903 | [JSON](clip_siglip_joint_control/results.json) |
| clip_siglip_joint_control | selected / seed=43 / metrics.score | 13.638044 | [JSON](clip_siglip_joint_control/results.json) |
| clip_siglip_joint_expanded | selected / seed=42 / metrics.score | 13.759991 | [JSON](clip_siglip_joint_expanded/results.json) |
| clip_siglip_joint_expanded | selected / seed=43 / metrics.score | 13.823993 | [JSON](clip_siglip_joint_expanded/results.json) |
| clip_siglip_joint_normalized | selected / seed=42 / metrics.score | 13.839345 | [JSON](clip_siglip_joint_normalized/results.json) |
| clip_siglip_joint_normalized | selected / seed=43 / metrics.score | 13.954284 | [JSON](clip_siglip_joint_normalized/results.json) |
| clip_siglip_joint_normalized_control | selected / seed=42 / metrics.score | 13.494898 | [JSON](clip_siglip_joint_normalized_control/results.json) |
| clip_siglip_joint_normalized_control | selected / seed=43 / metrics.score | 13.378551 | [JSON](clip_siglip_joint_normalized_control/results.json) |
| clip_siglip_joint_normalized_control_extra | selected / seed=44 / metrics.score | 13.423037 | [JSON](clip_siglip_joint_normalized_control_extra/results.json) |
| clip_siglip_joint_normalized_control_extra | selected / seed=45 / metrics.score | 13.394957 | [JSON](clip_siglip_joint_normalized_control_extra/results.json) |
| clip_siglip_joint_normalized_extra | selected / seed=44 / metrics.score | 13.769286 | [JSON](clip_siglip_joint_normalized_extra/results.json) |
| clip_siglip_joint_normalized_extra | selected / seed=45 / metrics.score | 13.938316 | [JSON](clip_siglip_joint_normalized_extra/results.json) |
| dinob_siglip_feature_fusion | selected / seed=42 / metrics.score | 13.717919 | [JSON](dinob_siglip_feature_fusion/results.json) |
| dinob_siglip_feature_fusion | selected / seed=43 / metrics.score | 13.264310 | [JSON](dinob_siglip_feature_fusion/results.json) |
| dinolreg_siglip_feature_fusion | selected / seed=42 / metrics.score | 13.573872 | [JSON](dinolreg_siglip_feature_fusion/results.json) |
| dinolreg_siglip_feature_fusion | selected / seed=43 / metrics.score | 13.707418 | [JSON](dinolreg_siglip_feature_fusion/results.json) |
| knn_siglip_screen | metrics.score | 12.097024 | [JSON](knn_siglip_screen/results.json) |
| siglip2_detailtiles_screen | selected / seed=42 / metrics.score | 13.873833 | [JSON](siglip2_detailtiles_screen/results.json) |
| siglip2_detailtiles_screen | selected / seed=43 / metrics.score | 13.812940 | [JSON](siglip2_detailtiles_screen/results.json) |
| siglip2_detailtiles_zero_control | selected / seed=42 / metrics.score | 13.944830 | [JSON](siglip2_detailtiles_zero_control/results.json) |
| siglip2_detailtiles_zero_control | selected / seed=43 / metrics.score | 13.806281 | [JSON](siglip2_detailtiles_zero_control/results.json) |
| siglip2_screen_groups | base / seed=42 / metrics.score | 13.405550 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base_tri / seed=42 / metrics.score | 13.260178 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base_render / seed=42 / metrics.score | 13.509634 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base_topology / seed=42 / metrics.score | 13.362003 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base_local / seed=42 / metrics.score | 13.131708 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base_ratio / seed=42 / metrics.score | 13.423900 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base / seed=43 / metrics.score | 13.451696 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base_tri / seed=43 / metrics.score | 13.318114 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base_render / seed=43 / metrics.score | 13.513858 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base_topology / seed=43 / metrics.score | 13.407296 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base_local / seed=43 / metrics.score | 13.543137 | [JSON](siglip2_screen_groups/results.json) |
| siglip2_screen_groups | base_ratio / seed=43 / metrics.score | 13.097902 | [JSON](siglip2_screen_groups/results.json) |
| siglip_aesthetic_expanded | selected / seed=42 / metrics.score | 13.686562 | [JSON](siglip_aesthetic_expanded/results.json) |
| siglip_aesthetic_expanded | selected / seed=43 / metrics.score | 13.992780 | [JSON](siglip_aesthetic_expanded/results.json) |
| siglip_aesthetic_expanded_control_extra | selected / seed=44 / metrics.score | 13.761443 | [JSON](siglip_aesthetic_expanded_control_extra/results.json) |
| siglip_aesthetic_expanded_control_extra | selected / seed=45 / metrics.score | 13.820190 | [JSON](siglip_aesthetic_expanded_control_extra/results.json) |
| siglip_aesthetic_expanded_extra | selected / seed=44 / metrics.score | 13.823197 | [JSON](siglip_aesthetic_expanded_extra/results.json) |
| siglip_aesthetic_expanded_extra | selected / seed=45 / metrics.score | 13.719314 | [JSON](siglip_aesthetic_expanded_extra/results.json) |
| siglip_aesthetic_extra | selected / seed=44 / metrics.score | 13.589527 | [JSON](siglip_aesthetic_extra/results.json) |
| siglip_aesthetic_extra | selected / seed=45 / metrics.score | 13.746270 | [JSON](siglip_aesthetic_extra/results.json) |
| siglip_aesthetic_screen | selected / seed=42 / metrics.score | 13.580544 | [JSON](siglip_aesthetic_screen/results.json) |
| siglip_aesthetic_screen | selected / seed=43 / metrics.score | 13.676857 | [JSON](siglip_aesthetic_screen/results.json) |
| siglip_aesthetic_shaded | selected / seed=42 / metrics.score | 13.680101 | [JSON](siglip_aesthetic_shaded/results.json) |
| siglip_aesthetic_shaded | selected / seed=43 / metrics.score | 13.735840 | [JSON](siglip_aesthetic_shaded/results.json) |
| siglip_aesthetic_shaded_extra | selected / seed=44 / metrics.score | 13.615402 | [JSON](siglip_aesthetic_shaded_extra/results.json) |
| siglip_aesthetic_shaded_extra | selected / seed=45 / metrics.score | 13.706061 | [JSON](siglip_aesthetic_shaded_extra/results.json) |
| siglip_asinh_expanded | selected / seed=42 / metrics.score | 13.756949 | [JSON](siglip_asinh_expanded/results.json) |
| siglip_asinh_expanded | selected / seed=43 / metrics.score | 13.747634 | [JSON](siglip_asinh_expanded/results.json) |
| siglip_asinh_geometry | selected / seed=42 / metrics.score | 13.806668 | [JSON](siglip_asinh_geometry/results.json) |
| siglip_asinh_geometry | selected / seed=43 / metrics.score | 13.555991 | [JSON](siglip_asinh_geometry/results.json) |
| siglip_count_aux | selected / seed=42 / metrics.score | 13.593923 | [JSON](siglip_count_aux/results.json) |
| siglip_count_aux | selected / seed=43 / metrics.score | 13.765955 | [JSON](siglip_count_aux/results.json) |
| siglip_count_aux_expanded | selected / seed=42 / metrics.score | 13.992588 | [JSON](siglip_count_aux_expanded/results.json) |
| siglip_count_aux_expanded | selected / seed=43 / metrics.score | 13.862072 | [JSON](siglip_count_aux_expanded/results.json) |
| siglip_count_control | selected / seed=42 / metrics.score | 13.573163 | [JSON](siglip_count_control/results.json) |
| siglip_count_control | selected / seed=43 / metrics.score | 13.624173 | [JSON](siglip_count_control/results.json) |
| siglip_count_control_expanded | selected / seed=42 / metrics.score | 13.631993 | [JSON](siglip_count_control_expanded/results.json) |
| siglip_count_control_expanded | selected / seed=43 / metrics.score | 13.896301 | [JSON](siglip_count_control_expanded/results.json) |
| siglip_dgcnn_extra | selected / seed=44 / metrics.score | 13.533451 | [JSON](siglip_dgcnn_extra/results.json) |
| siglip_dgcnn_extra | selected / seed=45 / metrics.score | 13.649660 | [JSON](siglip_dgcnn_extra/results.json) |
| siglip_dgcnn_random_extra | selected / seed=44 / metrics.score | 13.689100 | [JSON](siglip_dgcnn_random_extra/results.json) |
| siglip_dgcnn_random_extra | selected / seed=45 / metrics.score | 13.678924 | [JSON](siglip_dgcnn_random_extra/results.json) |
| siglip_dgcnn_random_screen | selected / seed=42 / metrics.score | 13.598463 | [JSON](siglip_dgcnn_random_screen/results.json) |
| siglip_dgcnn_random_screen | selected / seed=43 / metrics.score | 13.372780 | [JSON](siglip_dgcnn_random_screen/results.json) |
| siglip_dgcnn_screen | selected / seed=42 / metrics.score | 13.666056 | [JSON](siglip_dgcnn_screen/results.json) |
| siglip_dgcnn_screen | selected / seed=43 / metrics.score | 13.712963 | [JSON](siglip_dgcnn_screen/results.json) |
| siglip_ema095 | selected / seed=42 / metrics.score | 13.605841 | [JSON](siglip_ema095/results.json) |
| siglip_ema095 | selected / seed=43 / metrics.score | 13.581893 | [JSON](siglip_ema095/results.json) |
| siglip_ema099 | selected / seed=42 / metrics.score | 13.633923 | [JSON](siglip_ema099/results.json) |
| siglip_ema099 | selected / seed=43 / metrics.score | 13.285554 | [JSON](siglip_ema099/results.json) |
| siglip_four_views_train | selected / seed=42 / metrics.score | 13.596270 | [JSON](siglip_four_views_train/results.json) |
| siglip_four_views_train | selected / seed=43 / metrics.score | 13.365525 | [JSON](siglip_four_views_train/results.json) |
| siglip_geometry_film | selected / seed=42 / metrics.score | 13.258360 | [JSON](siglip_geometry_film/results.json) |
| siglip_geometry_film | selected / seed=43 / metrics.score | 13.554342 | [JSON](siglip_geometry_film/results.json) |
| siglip_geometry_film_control | selected / seed=42 / metrics.score | 13.595822 | [JSON](siglip_geometry_film_control/results.json) |
| siglip_geometry_film_control | selected / seed=43 / metrics.score | 13.525696 | [JSON](siglip_geometry_film_control/results.json) |
| siglip_head128_expanded | selected / seed=42 / metrics.score | 13.806263 | [JSON](siglip_head128_expanded/results.json) |
| siglip_head128_expanded | selected / seed=43 / metrics.score | 13.840529 | [JSON](siglip_head128_expanded/results.json) |
| siglip_head128_screen | selected / seed=42 / metrics.score | 13.787849 | [JSON](siglip_head128_screen/results.json) |
| siglip_head128_screen | selected / seed=43 / metrics.score | 13.739861 | [JSON](siglip_head128_screen/results.json) |
| siglip_head256_expanded_control | selected / seed=42 / metrics.score | 13.568228 | [JSON](siglip_head256_expanded_control/results.json) |
| siglip_head256_expanded_control | selected / seed=43 / metrics.score | 13.973162 | [JSON](siglip_head256_expanded_control/results.json) |
| siglip_intersection_control | selected / seed=42 / metrics.score | 13.590485 | [JSON](siglip_intersection_control/results.json) |
| siglip_intersection_control | selected / seed=43 / metrics.score | 13.862260 | [JSON](siglip_intersection_control/results.json) |
| siglip_intersection_screen | selected / seed=42 / metrics.score | 13.575143 | [JSON](siglip_intersection_screen/results.json) |
| siglip_intersection_screen | selected / seed=43 / metrics.score | 13.729837 | [JSON](siglip_intersection_screen/results.json) |
| siglip_kernel_ridge | 0 / seed=None / metrics.score | 12.967050 | [JSON](siglip_kernel_ridge/results.json) |
| siglip_kernel_ridge | 1 / seed=None / metrics.score | 12.747048 | [JSON](siglip_kernel_ridge/results.json) |
| siglip_kernel_ridge | 2 / seed=None / metrics.score | 11.962200 | [JSON](siglip_kernel_ridge/results.json) |
| siglip_missing_control | selected / seed=42 / metrics.score | 13.591193 | [JSON](siglip_missing_control/results.json) |
| siglip_missing_control | selected / seed=43 / metrics.score | 13.363792 | [JSON](siglip_missing_control/results.json) |
| siglip_missing_indicators | selected / seed=42 / metrics.score | 13.612577 | [JSON](siglip_missing_indicators/results.json) |
| siglip_missing_indicators | selected / seed=43 / metrics.score | 13.558580 | [JSON](siglip_missing_indicators/results.json) |
| siglip_no_pca_logistic | 0 / seed=None / metrics.score | 12.911335 | [JSON](siglip_no_pca_logistic/results.json) |
| siglip_no_pca_logistic | 1 / seed=None / metrics.score | 12.028787 | [JSON](siglip_no_pca_logistic/results.json) |
| siglip_no_pca_logistic | 2 / seed=None / metrics.score | 12.568055 | [JSON](siglip_no_pca_logistic/results.json) |
| siglip_openshape_control | selected / seed=42 / metrics.score | 13.626928 | [JSON](siglip_openshape_control/results.json) |
| siglip_openshape_control | selected / seed=43 / metrics.score | 13.769776 | [JSON](siglip_openshape_control/results.json) |
| siglip_openshape_screen | selected / seed=42 / metrics.score | 13.572649 | [JSON](siglip_openshape_screen/results.json) |
| siglip_openshape_screen | selected / seed=43 / metrics.score | 12.949255 | [JSON](siglip_openshape_screen/results.json) |
| siglip_pca_catboost | 0 / seed=None / metrics.score | 13.066687 | [JSON](siglip_pca_catboost/results.json) |
| siglip_pca_catboost | 1 / seed=None / metrics.score | 12.925437 | [JSON](siglip_pca_catboost/results.json) |
| siglip_pca_chain | 0 / seed=None / metrics.score | 12.857367 | [JSON](siglip_pca_chain/results.json) |
| siglip_pca_chain | 1 / seed=None / metrics.score | 12.546575 | [JSON](siglip_pca_chain/results.json) |
| siglip_pca_chain | 2 / seed=None / metrics.score | 11.859557 | [JSON](siglip_pca_chain/results.json) |
| siglip_pca_logistic | 0 / seed=None / metrics.score | 12.847017 | [JSON](siglip_pca_logistic/results.json) |
| siglip_pca_logistic | 1 / seed=None / metrics.score | 12.471849 | [JSON](siglip_pca_logistic/results.json) |
| siglip_pca_logistic | 2 / seed=None / metrics.score | 11.824278 | [JSON](siglip_pca_logistic/results.json) |
| siglip_pca_svm | 0 / seed=None / metrics.score | 12.406429 | [JSON](siglip_pca_svm/results.json) |
| siglip_pca_svm | 1 / seed=None / metrics.score | 12.898701 | [JSON](siglip_pca_svm/results.json) |
| siglip_pca_tabicl | 0 / seed=None / metrics.score | 11.884503 | [JSON](siglip_pca_tabicl/results.json) |
| siglip_point_random_slots | selected / seed=42 / metrics.score | 13.521210 | [JSON](siglip_point_random_slots/results.json) |
| siglip_point_random_slots | selected / seed=43 / metrics.score | 13.659552 | [JSON](siglip_point_random_slots/results.json) |
| siglip_point_slots | selected / seed=42 / metrics.score | 13.428451 | [JSON](siglip_point_slots/results.json) |
| siglip_point_slots | selected / seed=43 / metrics.score | 13.535438 | [JSON](siglip_point_slots/results.json) |
| siglip_primitive_screen | selected / seed=42 / metrics.score | 13.578939 | [JSON](siglip_primitive_screen/results.json) |
| siglip_primitive_screen | selected / seed=43 / metrics.score | 13.493565 | [JSON](siglip_primitive_screen/results.json) |
| siglip_primitive_slots | selected / seed=42 / metrics.score | 13.576109 | [JSON](siglip_primitive_slots/results.json) |
| siglip_primitive_slots | selected / seed=43 / metrics.score | 13.514976 | [JSON](siglip_primitive_slots/results.json) |
| siglip_primitive_slots_control | selected / seed=42 / metrics.score | 13.625639 | [JSON](siglip_primitive_slots_control/results.json) |
| siglip_primitive_slots_control | selected / seed=43 / metrics.score | 13.546130 | [JSON](siglip_primitive_slots_control/results.json) |
| siglip_primitive_zero | selected / seed=42 / metrics.score | 13.498766 | [JSON](siglip_primitive_zero/results.json) |
| siglip_primitive_zero | selected / seed=43 / metrics.score | 13.436989 | [JSON](siglip_primitive_zero/results.json) |
| siglip_quality_balanced | selected / seed=42 / metrics.score | 13.460418 | [JSON](siglip_quality_balanced/results.json) |
| siglip_quality_balanced | selected / seed=43 / metrics.score | 13.594486 | [JSON](siglip_quality_balanced/results.json) |
| siglip_quality_bounds1 | selected / seed=42 / metrics.score | 13.544514 | [JSON](siglip_quality_bounds1/results.json) |
| siglip_quality_bounds1 | selected / seed=43 / metrics.score | 13.587301 | [JSON](siglip_quality_bounds1/results.json) |
| siglip_quality_bounds5 | selected / seed=42 / metrics.score | 13.538384 | [JSON](siglip_quality_bounds5/results.json) |
| siglip_quality_bounds5 | selected / seed=43 / metrics.score | 13.823286 | [JSON](siglip_quality_bounds5/results.json) |
| siglip_quality_bounds5_expanded | selected / seed=42 / metrics.score | 13.847311 | [JSON](siglip_quality_bounds5_expanded/results.json) |
| siglip_quality_bounds5_expanded | selected / seed=43 / metrics.score | 13.622391 | [JSON](siglip_quality_bounds5_expanded/results.json) |
| siglip_quality_bounds5_extra | selected / seed=44 / metrics.score | 13.758398 | [JSON](siglip_quality_bounds5_extra/results.json) |
| siglip_quality_bounds5_extra | selected / seed=45 / metrics.score | 13.603233 | [JSON](siglip_quality_bounds5_extra/results.json) |
| siglip_quality_bounds_expanded_control | selected / seed=42 / metrics.score | 13.568228 | [JSON](siglip_quality_bounds_expanded_control/results.json) |
| siglip_quality_bounds_expanded_control | selected / seed=43 / metrics.score | 13.973162 | [JSON](siglip_quality_bounds_expanded_control/results.json) |
| siglip_quality_rank01 | selected / seed=42 / metrics.score | 13.637052 | [JSON](siglip_quality_rank01/results.json) |
| siglip_quality_rank01 | selected / seed=43 / metrics.score | 13.742340 | [JSON](siglip_quality_rank01/results.json) |
| siglip_quality_rank_control | selected / seed=42 / metrics.score | 13.625639 | [JSON](siglip_quality_rank_control/results.json) |
| siglip_quality_rank_control | selected / seed=43 / metrics.score | 13.546130 | [JSON](siglip_quality_rank_control/results.json) |
| siglip_quality_rank_expanded | selected / seed=42 / metrics.score | 13.829932 | [JSON](siglip_quality_rank_expanded/results.json) |
| siglip_quality_rank_expanded | selected / seed=43 / metrics.score | 14.023929 | [JSON](siglip_quality_rank_expanded/results.json) |
| siglip_quality_rank_expanded_control | selected / seed=42 / metrics.score | 13.568228 | [JSON](siglip_quality_rank_expanded_control/results.json) |
| siglip_quality_rank_expanded_control | selected / seed=43 / metrics.score | 13.973162 | [JSON](siglip_quality_rank_expanded_control/results.json) |
| siglip_quality_rank_extra | selected / seed=44 / metrics.score | 13.622136 | [JSON](siglip_quality_rank_extra/results.json) |
| siglip_quality_rank_extra | selected / seed=45 / metrics.score | 13.749191 | [JSON](siglip_quality_rank_extra/results.json) |
| siglip_quality_rank_extra_control | selected / seed=44 / metrics.score | 13.647218 | [JSON](siglip_quality_rank_extra_control/results.json) |
| siglip_quality_rank_extra_control | selected / seed=45 / metrics.score | 13.645471 | [JSON](siglip_quality_rank_extra_control/results.json) |
| siglip_query_head | selected / seed=42 / metrics.score | 13.048542 | [JSON](siglip_query_head/results.json) |
| siglip_query_head | selected / seed=43 / metrics.score | 13.265242 | [JSON](siglip_query_head/results.json) |
| siglip_raw_catboost | 0 / seed=None / metrics.score | 13.274512 | [JSON](siglip_raw_catboost/results.json) |
| siglip_raw_catboost | 1 / seed=None / metrics.score | 13.219684 | [JSON](siglip_raw_catboost/results.json) |
| siglip_raw_duplicate_control | selected / seed=42 / metrics.score | 13.715645 | [JSON](siglip_raw_duplicate_control/results.json) |
| siglip_raw_duplicate_control | selected / seed=43 / metrics.score | 13.586375 | [JSON](siglip_raw_duplicate_control/results.json) |
| siglip_raw_shaded_joint | selected / seed=42 / metrics.score | 13.603300 | [JSON](siglip_raw_shaded_joint/results.json) |
| siglip_raw_shaded_joint | selected / seed=43 / metrics.score | 13.722937 | [JSON](siglip_raw_shaded_joint/results.json) |
| siglip_raw_shading_control_extra | selected / seed=44 / metrics.score | 13.647218 | [JSON](siglip_raw_shading_control_extra/results.json) |
| siglip_raw_shading_control_extra | selected / seed=45 / metrics.score | 13.645471 | [JSON](siglip_raw_shading_control_extra/results.json) |
| siglip_rdrop_01 | selected / seed=42 / metrics.score | 13.597534 | [JSON](siglip_rdrop_01/results.json) |
| siglip_rdrop_01 | selected / seed=43 / metrics.score | 13.655438 | [JSON](siglip_rdrop_01/results.json) |
| siglip_rdrop_1 | selected / seed=42 / metrics.score | 13.562355 | [JSON](siglip_rdrop_1/results.json) |
| siglip_rdrop_1 | selected / seed=43 / metrics.score | 13.408936 | [JSON](siglip_rdrop_1/results.json) |
| siglip_rdrop_two_pass_control | selected / seed=42 / metrics.score | 13.698275 | [JSON](siglip_rdrop_two_pass_control/results.json) |
| siglip_rdrop_two_pass_control | selected / seed=43 / metrics.score | 13.351729 | [JSON](siglip_rdrop_two_pass_control/results.json) |
| siglip_robust_gce | selected / seed=42 / metrics.score | 13.887189 | [JSON](siglip_robust_gce/results.json) |
| siglip_robust_gce | selected / seed=43 / metrics.score | 13.741438 | [JSON](siglip_robust_gce/results.json) |
| siglip_robust_gce_expanded | selected / seed=42 / metrics.score | 13.575184 | [JSON](siglip_robust_gce_expanded/results.json) |
| siglip_robust_gce_expanded | selected / seed=43 / metrics.score | 13.842848 | [JSON](siglip_robust_gce_expanded/results.json) |
| siglip_screen_lr_control | selected / seed=42 / metrics.score | 13.625639 | [JSON](siglip_screen_lr_control/results.json) |
| siglip_screen_lr_control | selected / seed=43 / metrics.score | 13.546130 | [JSON](siglip_screen_lr_control/results.json) |
| siglip_screen_slower_lr | selected / seed=42 / metrics.score | 12.581368 | [JSON](siglip_screen_slower_lr/results.json) |
| siglip_screen_slower_lr | selected / seed=43 / metrics.score | 12.798711 | [JSON](siglip_screen_slower_lr/results.json) |
| siglip_separate_fusion_norm | selected / seed=42 / metrics.score | 13.699737 | [JSON](siglip_separate_fusion_norm/results.json) |
| siglip_separate_fusion_norm | selected / seed=43 / metrics.score | 13.478760 | [JSON](siglip_separate_fusion_norm/results.json) |
| siglip_shading_extra | selected / seed=44 / metrics.score | 13.802398 | [JSON](siglip_shading_extra/results.json) |
| siglip_shading_extra | selected / seed=45 / metrics.score | 13.557028 | [JSON](siglip_shading_extra/results.json) |
| siglip_shading_screen | selected / seed=42 / metrics.score | 13.589690 | [JSON](siglip_shading_screen/results.json) |
| siglip_shading_screen | selected / seed=43 / metrics.score | 13.873812 | [JSON](siglip_shading_screen/results.json) |
| siglip_shape_distribution | selected / seed=42 / metrics.score | 13.620865 | [JSON](siglip_shape_distribution/results.json) |
| siglip_shape_distribution | selected / seed=43 / metrics.score | 13.434548 | [JSON](siglip_shape_distribution/results.json) |
| siglip_spatial_control | selected / seed=42 / metrics.score | 13.455877 | [JSON](siglip_spatial_control/results.json) |
| siglip_spatial_control | selected / seed=43 / metrics.score | 13.335372 | [JSON](siglip_spatial_control/results.json) |
| siglip_spatial_screen | selected / seed=42 / metrics.score | 13.237115 | [JSON](siglip_spatial_screen/results.json) |
| siglip_spatial_screen | selected / seed=43 / metrics.score | 13.253713 | [JSON](siglip_spatial_screen/results.json) |
| siglip_view_relations | selected / seed=42 / metrics.score | 13.647337 | [JSON](siglip_view_relations/results.json) |
| siglip_view_relations | selected / seed=43 / metrics.score | 13.478850 | [JSON](siglip_view_relations/results.json) |
| siglip_view_relations_control | selected / seed=42 / metrics.score | 13.624986 | [JSON](siglip_view_relations_control/results.json) |
| siglip_view_relations_control | selected / seed=43 / metrics.score | 13.444315 | [JSON](siglip_view_relations_control/results.json) |
| siglip_visual_standardization | selected / seed=42 / metrics.score | 13.243241 | [JSON](siglip_visual_standardization/results.json) |
| siglip_visual_standardization | selected / seed=43 / metrics.score | 13.488022 | [JSON](siglip_visual_standardization/results.json) |
| clip_siglip_normalized_comparison | Числовой score не извлечён; смотреть источник | — | [JSON](clip_siglip_normalized_comparison.json) |
| siglip2_bce_comparison | results.baseline.cross_calibrated.score | 13.994054 | [JSON](siglip2_bce_comparison.json) |
| siglip2_bce_comparison | results.baseline.same_rows_tuned.score | 14.224991 | [JSON](siglip2_bce_comparison.json) |
| siglip2_bce_comparison | results.candidate.cross_calibrated.score | 13.798199 | [JSON](siglip2_bce_comparison.json) |
| siglip2_bce_comparison | results.candidate.same_rows_tuned.score | 14.234943 | [JSON](siglip2_bce_comparison.json) |
| siglip2_finetune_epoch1_comparison | results.baseline.cross_calibrated.score | 13.994054 | [JSON](siglip2_finetune_epoch1_comparison.json) |
| siglip2_finetune_epoch1_comparison | results.baseline.same_rows_tuned.score | 14.224991 | [JSON](siglip2_finetune_epoch1_comparison.json) |
| siglip2_finetune_epoch1_comparison | results.candidate.cross_calibrated.score | 14.163815 | [JSON](siglip2_finetune_epoch1_comparison.json) |
| siglip2_finetune_epoch1_comparison | results.candidate.same_rows_tuned.score | 14.382990 | [JSON](siglip2_finetune_epoch1_comparison.json) |
| siglip2_finetune_final_comparison | results.baseline.cross_calibrated.score | 13.994054 | [JSON](siglip2_finetune_final_comparison.json) |
| siglip2_finetune_final_comparison | results.baseline.same_rows_tuned.score | 14.224991 | [JSON](siglip2_finetune_final_comparison.json) |
| siglip2_finetune_final_comparison | results.candidate.cross_calibrated.score | 14.163815 | [JSON](siglip2_finetune_final_comparison.json) |
| siglip2_finetune_final_comparison | results.candidate.same_rows_tuned.score | 14.382990 | [JSON](siglip2_finetune_final_comparison.json) |
| siglip2_fullblocks_epoch1_comparison | results.baseline.cross_calibrated.score | 14.163815 | [JSON](siglip2_fullblocks_epoch1_comparison.json) |
| siglip2_fullblocks_epoch1_comparison | results.baseline.same_rows_tuned.score | 14.382990 | [JSON](siglip2_fullblocks_epoch1_comparison.json) |
| siglip2_fullblocks_epoch1_comparison | results.candidate.cross_calibrated.score | 14.006637 | [JSON](siglip2_fullblocks_epoch1_comparison.json) |
| siglip2_fullblocks_epoch1_comparison | results.candidate.same_rows_tuned.score | 14.180602 | [JSON](siglip2_fullblocks_epoch1_comparison.json) |
| siglip2_metric_finetune_comparison | results.baseline.cross_calibrated.score | 14.163815 | [JSON](siglip2_metric_finetune_comparison.json) |
| siglip2_metric_finetune_comparison | results.baseline.same_rows_tuned.score | 14.382990 | [JSON](siglip2_metric_finetune_comparison.json) |
| siglip2_metric_finetune_comparison | results.candidate.cross_calibrated.score | 14.288070 | [JSON](siglip2_metric_finetune_comparison.json) |
| siglip2_metric_finetune_comparison | results.candidate.same_rows_tuned.score | 14.464500 | [JSON](siglip2_metric_finetune_comparison.json) |
| siglip2_rank_head_comparison | results.baseline.cross_calibrated.score | 13.798199 | [JSON](siglip2_rank_head_comparison.json) |
| siglip2_rank_head_comparison | results.baseline.same_rows_tuned.score | 14.234943 | [JSON](siglip2_rank_head_comparison.json) |
| siglip2_rank_head_comparison | results.candidate.cross_calibrated.score | 13.936434 | [JSON](siglip2_rank_head_comparison.json) |
| siglip2_rank_head_comparison | results.candidate.same_rows_tuned.score | 14.230066 | [JSON](siglip2_rank_head_comparison.json) |
| siglip_aesthetic_shaded_comparison | Числовой score не извлечён; смотреть источник | — | [JSON](siglip_aesthetic_shaded_comparison.json) |
| siglip_fullblocks_final_comparison | results.baseline.cross_calibrated.score | 14.163815 | [JSON](siglip_fullblocks_final_comparison.json) |
| siglip_fullblocks_final_comparison | results.baseline.same_rows_tuned.score | 14.382990 | [JSON](siglip_fullblocks_final_comparison.json) |
| siglip_fullblocks_final_comparison | results.candidate.cross_calibrated.score | 13.884280 | [JSON](siglip_fullblocks_final_comparison.json) |
| siglip_fullblocks_final_comparison | results.candidate.same_rows_tuned.score | 14.256829 | [JSON](siglip_fullblocks_final_comparison.json) |
| single19_siglip_last1_fold1_comparison | results.baseline.cross_calibrated.score | 14.232869 | [JSON](single19_siglip_last1_fold1_comparison.json) |
| single19_siglip_last1_fold1_comparison | results.baseline.same_rows_tuned.score | 14.536752 | [JSON](single19_siglip_last1_fold1_comparison.json) |
| single19_siglip_last1_fold1_comparison | results.candidate.cross_calibrated.score | 14.341178 | [JSON](single19_siglip_last1_fold1_comparison.json) |
| single19_siglip_last1_fold1_comparison | results.candidate.same_rows_tuned.score | 14.547494 | [JSON](single19_siglip_last1_fold1_comparison.json) |
| single19_siglip_pool_fold0_comparison | results.baseline.cross_calibrated.score | 14.288070 | [JSON](single19_siglip_pool_fold0_comparison.json) |
| single19_siglip_pool_fold0_comparison | results.baseline.same_rows_tuned.score | 14.464500 | [JSON](single19_siglip_pool_fold0_comparison.json) |
| single19_siglip_pool_fold0_comparison | results.candidate.cross_calibrated.score | 13.995874 | [JSON](single19_siglip_pool_fold0_comparison.json) |
| single19_siglip_pool_fold0_comparison | results.candidate.same_rows_tuned.score | 14.319935 | [JSON](single19_siglip_pool_fold0_comparison.json) |
| single19_siglip_pool_fold1_comparison | results.baseline.cross_calibrated.score | 14.232869 | [JSON](single19_siglip_pool_fold1_comparison.json) |
| single19_siglip_pool_fold1_comparison | results.baseline.same_rows_tuned.score | 14.536752 | [JSON](single19_siglip_pool_fold1_comparison.json) |
| single19_siglip_pool_fold1_comparison | results.candidate.cross_calibrated.score | 14.377655 | [JSON](single19_siglip_pool_fold1_comparison.json) |
| single19_siglip_pool_fold1_comparison | results.candidate.same_rows_tuned.score | 14.583866 | [JSON](single19_siglip_pool_fold1_comparison.json) |

</details>

<details>
<summary>Другие модели и гипотезы — 49 записей результатов/сравнений</summary>

| Эксперимент | Вариант / seed / поле метрики | Score | Источник |
| --- | --- | ---: | --- |
| convnext_l384_screen_v1 | images_only / seed=42 / metrics.score | 11.296346 | [JSON](convnext_l384_screen_v1/results.json) |
| convnext_l384_screen_v1 | selected / seed=42 / metrics.score | 12.287613 | [JSON](convnext_l384_screen_v1/results.json) |
| convnext_l384_screen_v1 | images_only / seed=43 / metrics.score | 11.425787 | [JSON](convnext_l384_screen_v1/results.json) |
| convnext_l384_screen_v1 | selected / seed=43 / metrics.score | 12.527010 | [JSON](convnext_l384_screen_v1/results.json) |
| feature_screen_cls | selected / seed=42 / metrics.score | 13.107401 | [JSON](feature_screen_cls/results.json) |
| feature_screen_cls | selected / seed=43 / metrics.score | 13.189355 | [JSON](feature_screen_cls/results.json) |
| feature_screen_crop | selected / seed=42 / metrics.score | 13.331142 | [JSON](feature_screen_crop/results.json) |
| feature_screen_crop | selected / seed=43 / metrics.score | 13.258390 | [JSON](feature_screen_crop/results.json) |
| feature_screen_dropout06 | selected / seed=42 / metrics.score | 12.890311 | [JSON](feature_screen_dropout06/results.json) |
| feature_screen_dropout06 | selected / seed=43 / metrics.score | 13.006498 | [JSON](feature_screen_dropout06/results.json) |
| feature_screen_groups_v1 | base / seed=42 / metrics.score | 13.219568 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base_tri / seed=42 / metrics.score | 12.901497 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base_render / seed=42 / metrics.score | 13.001817 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base_topology / seed=42 / metrics.score | 13.253638 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base_local / seed=42 / metrics.score | 13.298423 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base_ratio / seed=42 / metrics.score | 13.001439 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base / seed=43 / metrics.score | 13.148404 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base_tri / seed=43 / metrics.score | 13.108296 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base_render / seed=43 / metrics.score | 13.016532 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base_topology / seed=43 / metrics.score | 13.086304 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base_local / seed=43 / metrics.score | 13.298258 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_groups_v1 | base_ratio / seed=43 / metrics.score | 13.148540 | [JSON](feature_screen_groups_v1/results.json) |
| feature_screen_local_expanded | selected / seed=42 / metrics.score | 13.220605 | [JSON](feature_screen_local_expanded/results.json) |
| feature_screen_local_expanded | selected_local / seed=42 / metrics.score | 13.301347 | [JSON](feature_screen_local_expanded/results.json) |
| feature_screen_local_expanded | selected / seed=43 / metrics.score | 13.130486 | [JSON](feature_screen_local_expanded/results.json) |
| feature_screen_local_expanded | selected_local / seed=43 / metrics.score | 13.377020 | [JSON](feature_screen_local_expanded/results.json) |
| feature_screen_local_increment | selected / seed=42 / metrics.score | 13.355561 | [JSON](feature_screen_local_increment/results.json) |
| feature_screen_local_increment | selected_local / seed=42 / metrics.score | 13.611859 | [JSON](feature_screen_local_increment/results.json) |
| feature_screen_local_increment | selected / seed=43 / metrics.score | 13.190331 | [JSON](feature_screen_local_increment/results.json) |
| feature_screen_local_increment | selected_local / seed=43 / metrics.score | 13.210288 | [JSON](feature_screen_local_increment/results.json) |
| feature_screen_local_increment_confirm | selected / seed=44 / metrics.score | 13.177087 | [JSON](feature_screen_local_increment_confirm/results.json) |
| feature_screen_local_increment_confirm | selected_local / seed=44 / metrics.score | 13.310533 | [JSON](feature_screen_local_increment_confirm/results.json) |
| feature_screen_local_increment_confirm | selected / seed=45 / metrics.score | 13.044018 | [JSON](feature_screen_local_increment_confirm/results.json) |
| feature_screen_local_increment_confirm | selected_local / seed=45 / metrics.score | 13.139913 | [JSON](feature_screen_local_increment_confirm/results.json) |
| feature_screen_patch | selected / seed=42 / metrics.score | 13.227021 | [JSON](feature_screen_patch/results.json) |
| feature_screen_patch | selected / seed=43 / metrics.score | 13.202993 | [JSON](feature_screen_patch/results.json) |
| feature_screen_positions | selected / seed=42 / metrics.score | 13.356630 | [JSON](feature_screen_positions/results.json) |
| feature_screen_positions | selected / seed=43 / metrics.score | 13.144559 | [JSON](feature_screen_positions/results.json) |
| feature_screen_quantile | selected / seed=42 / metrics.score | 13.376403 | [JSON](feature_screen_quantile/results.json) |
| feature_screen_quantile | selected / seed=43 / metrics.score | 13.160743 | [JSON](feature_screen_quantile/results.json) |
| feature_screen_unweighted | selected / seed=42 / metrics.score | 13.578689 | [JSON](feature_screen_unweighted/results.json) |
| feature_screen_unweighted | selected / seed=43 / metrics.score | 13.255635 | [JSON](feature_screen_unweighted/results.json) |
| feature_screen_unweighted_expanded | selected / seed=42 / metrics.score | 13.053797 | [JSON](feature_screen_unweighted_expanded/results.json) |
| feature_screen_unweighted_expanded | selected / seed=43 / metrics.score | 13.247641 | [JSON](feature_screen_unweighted_expanded/results.json) |
| feature_screen_v1 | images_only / seed=42 / metrics.score | 12.746554 | [JSON](feature_screen_v1/results.json) |
| feature_screen_v1 | base / seed=42 / metrics.score | 13.219568 | [JSON](feature_screen_v1/results.json) |
| feature_screen_v1 | selected / seed=42 / metrics.score | 13.355561 | [JSON](feature_screen_v1/results.json) |
| feature_screen_v1 | all / seed=42 / metrics.score | 13.344745 | [JSON](feature_screen_v1/results.json) |
| feature_screen_v1 | images_only / seed=43 / metrics.score | 12.922767 | [JSON](feature_screen_v1/results.json) |
| feature_screen_v1 | base / seed=43 / metrics.score | 13.148404 | [JSON](feature_screen_v1/results.json) |
| feature_screen_v1 | selected / seed=43 / metrics.score | 13.190331 | [JSON](feature_screen_v1/results.json) |
| feature_screen_v1 | all / seed=43 / metrics.score | 13.239712 | [JSON](feature_screen_v1/results.json) |
| sam_b512_screen_v1 | images_only / seed=42 / metrics.score | 8.795694 | [JSON](sam_b512_screen_v1/results.json) |
| sam_b512_screen_v1 | selected / seed=42 / metrics.score | 11.658819 | [JSON](sam_b512_screen_v1/results.json) |
| sam_b512_screen_v1 | images_only / seed=43 / metrics.score | 9.042270 | [JSON](sam_b512_screen_v1/results.json) |
| sam_b512_screen_v1 | selected / seed=43 / metrics.score | 11.905101 | [JSON](sam_b512_screen_v1/results.json) |
| single19_cpu_duplicate_audit | reports.png_file.deterministic_group_ceiling.score | 20.000000 | [JSON](single19_cpu_duplicate_audit/results.json) |
| single19_cpu_duplicate_audit | reports.decoded_rgb.deterministic_group_ceiling.score | 20.000000 | [JSON](single19_cpu_duplicate_audit/results.json) |
| single19_cpu_duplicate_audit | reports.frozen_siglip_descriptor.deterministic_group_ceiling.score | 20.000000 | [JSON](single19_cpu_duplicate_audit/results.json) |
| single19_cpu_duplicate_audit | reports.decoded_rgb_plus_geometry.deterministic_group_ceiling.score | 20.000000 | [JSON](single19_cpu_duplicate_audit/results.json) |
| single19_cpu_duplicate_audit | reports.frozen_siglip_descriptor_plus_geometry.deterministic_group_ceiling.score | 20.000000 | [JSON](single19_cpu_duplicate_audit/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[0].calibration.score | 13.873122 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[1].calibration.score | 13.873122 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[2].calibration.score | 13.873122 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[3].calibration.score | 13.873122 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[4].calibration.score | 13.649669 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[5].calibration.score | 13.649669 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[6].calibration.score | 13.649669 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[7].calibration.score | 13.649669 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[8].calibration.score | 12.722797 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[9].calibration.score | 12.722797 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[10].calibration.score | 12.738250 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / calibration_candidates[11].calibration.score | 12.722797 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 0 / seed=None / screen.score | 12.982978 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[0].calibration.score | 12.509661 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[1].calibration.score | 12.509661 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[2].calibration.score | 12.509661 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[3].calibration.score | 12.509661 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[4].calibration.score | 13.298174 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[5].calibration.score | 13.298174 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[6].calibration.score | 13.298174 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[7].calibration.score | 13.298174 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[8].calibration.score | 13.448690 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[9].calibration.score | 13.448690 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[10].calibration.score | 13.448690 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / calibration_candidates[11].calibration.score | 13.413046 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_cpu_pls_v1 | 1 / seed=None / screen.score | 12.968844 | [JSON](single19_cpu_pls_v1/results.json) |
| single19_dense_gate | zero / seed=42 / metrics.score | 13.208548 | [JSON](single19_dense_gate/results.json) |
| single19_dense_gate | dense / seed=42 / metrics.score | 13.406006 | [JSON](single19_dense_gate/results.json) |
| single19_dense_gate | zero / seed=43 / metrics.score | 13.391657 | [JSON](single19_dense_gate/results.json) |
| single19_dense_gate | dense / seed=43 / metrics.score | 13.698037 | [JSON](single19_dense_gate/results.json) |
| single19_dense_gate_batch64 | zero / seed=42 / metrics.score | 13.584364 | [JSON](single19_dense_gate_batch64/results.json) |
| single19_dense_gate_batch64 | dense / seed=42 / metrics.score | 13.614087 | [JSON](single19_dense_gate_batch64/results.json) |
| single19_dense_gate_batch64 | zero / seed=43 / metrics.score | 13.404454 | [JSON](single19_dense_gate_batch64/results.json) |
| single19_dense_gate_batch64 | dense / seed=43 / metrics.score | 13.388647 | [JSON](single19_dense_gate_batch64/results.json) |
| single19_domain_gate | original / seed=42 / metrics.score | 13.309287 | [JSON](single19_domain_gate/results.json) |
| single19_domain_gate | adapted / seed=42 / metrics.score | 11.650489 | [JSON](single19_domain_gate/results.json) |
| single19_domain_gate | original / seed=43 / metrics.score | 12.858797 | [JSON](single19_domain_gate/results.json) |
| single19_domain_gate | adapted / seed=43 / metrics.score | 11.575606 | [JSON](single19_domain_gate/results.json) |
| single19_eval_throughput | head_results[0].metric.score | 13.909406 | [JSON](single19_eval_throughput/results.json) |
| single19_eval_throughput | head_results[1].metric.score | 13.909406 | [JSON](single19_eval_throughput/results.json) |
| single19_eval_throughput | head_results[2].metric.score | 13.909406 | [JSON](single19_eval_throughput/results.json) |
| single19_head_joint | 0 / seed=42 / metrics.score | 13.625639 | [JSON](single19_head_joint/results.json) |
| single19_head_joint | 0 / seed=42 / direct_metrics.score | 13.403048 | [JSON](single19_head_joint/results.json) |
| single19_head_joint | 1 / seed=42 / metrics.score | 13.411056 | [JSON](single19_head_joint/results.json) |
| single19_head_joint | 1 / seed=42 / direct_metrics.score | 13.663658 | [JSON](single19_head_joint/results.json) |
| single19_head_joint | 2 / seed=43 / metrics.score | 13.546130 | [JSON](single19_head_joint/results.json) |
| single19_head_joint | 2 / seed=43 / direct_metrics.score | 13.569145 | [JSON](single19_head_joint/results.json) |
| single19_head_joint | 3 / seed=43 / metrics.score | 13.714271 | [JSON](single19_head_joint/results.json) |
| single19_head_joint | 3 / seed=43 / direct_metrics.score | 13.637643 | [JSON](single19_head_joint/results.json) |
| single19_head_joint_expanded | 0 / seed=42 / metrics.score | 13.568228 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 0 / seed=42 / direct_metrics.score | 13.873032 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 1 / seed=42 / metrics.score | 13.758863 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 1 / seed=42 / direct_metrics.score | 13.833646 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 2 / seed=43 / metrics.score | 13.918960 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 2 / seed=43 / direct_metrics.score | 13.917823 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 3 / seed=43 / metrics.score | 13.792229 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 3 / seed=43 / direct_metrics.score | 13.838811 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 4 / seed=44 / metrics.score | 13.765339 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 4 / seed=44 / direct_metrics.score | 13.785526 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 5 / seed=44 / metrics.score | 13.766629 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 5 / seed=44 / direct_metrics.score | 13.774680 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 6 / seed=45 / metrics.score | 13.815643 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 6 / seed=45 / direct_metrics.score | 13.545389 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 7 / seed=45 / metrics.score | 13.967380 | [JSON](single19_head_joint_expanded/results.json) |
| single19_head_joint_expanded | 7 / seed=45 / direct_metrics.score | 13.915948 | [JSON](single19_head_joint_expanded/results.json) |
| single19_knn_full | candidate.score | 12.545805 | [JSON](single19_knn_full/results.json) |
| single19_knn_full | simple_knn_exact_ids.score | 12.097024 | [JSON](single19_knn_full/results.json) |
| single19_knn_full | neural_metric_controls[0].score | 13.325875 | [JSON](single19_knn_full/results.json) |
| single19_knn_full | neural_metric_controls[1].score | 13.619748 | [JSON](single19_knn_full/results.json) |
| single19_metric_rank01 | selected / seed=42 / metrics.score | 13.106850 | [JSON](single19_metric_rank01/results.json) |
| single19_metric_rank01 | selected / seed=43 / metrics.score | 13.445787 | [JSON](single19_metric_rank01/results.json) |
| single19_metric_rank_control | selected / seed=42 / metrics.score | 13.325875 | [JSON](single19_metric_rank_control/results.json) |
| single19_metric_rank_control | selected / seed=43 / metrics.score | 13.619748 | [JSON](single19_metric_rank_control/results.json) |
| single19_quality_curriculum | zero / seed=42 / metrics.score | 13.325875 | [JSON](single19_quality_curriculum/results.json) |
| single19_quality_curriculum | curriculum / seed=42 / metrics.score | 13.309796 | [JSON](single19_quality_curriculum/results.json) |
| single19_quality_curriculum | zero / seed=43 / metrics.score | 13.619748 | [JSON](single19_quality_curriculum/results.json) |
| single19_quality_curriculum | curriculum / seed=43 / metrics.score | 13.335236 | [JSON](single19_quality_curriculum/results.json) |
| single19_quality_feature_adversary | zero / seed=42 / metrics.score | 13.325875 | [JSON](single19_quality_feature_adversary/results.json) |
| single19_quality_feature_adversary | adversarial / seed=42 / metrics.score | 13.208835 | [JSON](single19_quality_feature_adversary/results.json) |
| single19_quality_feature_adversary | zero / seed=43 / metrics.score | 13.619748 | [JSON](single19_quality_feature_adversary/results.json) |
| single19_quality_feature_adversary | adversarial / seed=43 / metrics.score | 13.475337 | [JSON](single19_quality_feature_adversary/results.json) |
| single19_quality_strata_gate | 0 / seed=42 / metrics.score | 13.325875 | [JSON](single19_quality_strata_gate/results.json) |
| single19_quality_strata_gate | 1 / seed=42 / metrics.score | 12.913828 | [JSON](single19_quality_strata_gate/results.json) |
| single19_quality_strata_gate | 2 / seed=43 / metrics.score | 13.619748 | [JSON](single19_quality_strata_gate/results.json) |
| single19_quality_strata_gate | 3 / seed=43 / metrics.score | 13.673999 | [JSON](single19_quality_strata_gate/results.json) |
| single19_sam_gate | rho0 / seed=42 / metrics.score | 13.325875 | [JSON](single19_sam_gate/results.json) |
| single19_sam_gate | rho005 / seed=42 / metrics.score | 13.212330 | [JSON](single19_sam_gate/results.json) |
| single19_sam_gate | rho0 / seed=43 / metrics.score | 13.619748 | [JSON](single19_sam_gate/results.json) |
| single19_sam_gate | rho005 / seed=43 / metrics.score | 13.236994 | [JSON](single19_sam_gate/results.json) |
| single19_sam_gate_independent | rho0 / seed=42 / metrics.score | 13.325875 | [JSON](single19_sam_gate_independent/results.json) |
| single19_sam_gate_independent | rho005 / seed=42 / metrics.score | 13.212330 | [JSON](single19_sam_gate_independent/results.json) |
| single19_sam_gate_independent | rho0 / seed=43 / metrics.score | 13.619748 | [JSON](single19_sam_gate_independent/results.json) |
| single19_sam_gate_independent | rho005 / seed=43 / metrics.score | 13.236994 | [JSON](single19_sam_gate_independent/results.json) |
| single19_topology_csr | Числовой score не извлечён; смотреть источник | — | [JSON](single19_topology_csr/results.json) |
| single19_topology_csr_retry | Числовой score не извлечён; смотреть источник | — | [JSON](single19_topology_csr_retry/results.json) |
| single19_topology_feasibility | Числовой score не извлечён; смотреть источник | — | [JSON](single19_topology_feasibility/results.json) |
| single19_topology_gate | zero / seed=42 / metrics.score | 13.092141 | [JSON](single19_topology_gate/results.json) |
| single19_topology_gate | noedges / seed=42 / metrics.score | 13.011019 | [JSON](single19_topology_gate/results.json) |
| single19_topology_gate | adjacency / seed=42 / metrics.score | 13.128438 | [JSON](single19_topology_gate/results.json) |
| single19_topology_gate | zero / seed=43 / metrics.score | 13.530026 | [JSON](single19_topology_gate/results.json) |
| single19_topology_gate | noedges / seed=43 / metrics.score | 13.570320 | [JSON](single19_topology_gate/results.json) |
| single19_topology_gate | adjacency / seed=43 / metrics.score | 13.531739 | [JSON](single19_topology_gate/results.json) |
| single19_view_mil_aux | zero / seed=42 / metrics.score | 13.325875 | [JSON](single19_view_mil_aux/results.json) |
| single19_view_mil_aux | mil / seed=42 / metrics.score | 13.339622 | [JSON](single19_view_mil_aux/results.json) |
| single19_view_mil_aux | zero / seed=43 / metrics.score | 13.619748 | [JSON](single19_view_mil_aux/results.json) |
| single19_view_mil_aux | mil / seed=43 / metrics.score | 13.608540 | [JSON](single19_view_mil_aux/results.json) |
| single19_view_pool | zero / seed=42 / metrics.score | 13.325875 | [JSON](single19_view_pool/results.json) |
| single19_view_pool | covariance / seed=42 / metrics.score | 13.043004 | [JSON](single19_view_pool/results.json) |
| single19_view_pool | zero / seed=43 / metrics.score | 13.619748 | [JSON](single19_view_pool/results.json) |
| single19_view_pool | covariance / seed=43 / metrics.score | 13.446912 | [JSON](single19_view_pool/results.json) |
| single19_view_pool_superseded_control | zero / seed=42 / metrics.score | 13.291459 | [JSON](single19_view_pool_superseded_control/results.json) |
| single19_view_pool_superseded_control | covariance / seed=42 / metrics.score | 13.043004 | [JSON](single19_view_pool_superseded_control/results.json) |
| single19_view_pool_superseded_control | zero / seed=43 / metrics.score | 13.693656 | [JSON](single19_view_pool_superseded_control/results.json) |
| single19_visual_geo_gate | zero / seed=42 / metrics.score | 13.646194 | [JSON](single19_visual_geo_gate/results.json) |
| single19_visual_geo_gate | visual / seed=42 / metrics.score | 13.663217 | [JSON](single19_visual_geo_gate/results.json) |
| single19_visual_geo_gate | zero / seed=43 / metrics.score | 13.498242 | [JSON](single19_visual_geo_gate/results.json) |
| single19_visual_geo_gate | visual / seed=43 / metrics.score | 13.762801 | [JSON](single19_visual_geo_gate/results.json) |
| single19_visual_geo_gate_expanded | zero / seed=42 / metrics.score | 13.578894 | [JSON](single19_visual_geo_gate_expanded/results.json) |
| single19_visual_geo_gate_expanded | visual / seed=42 / metrics.score | 13.721631 | [JSON](single19_visual_geo_gate_expanded/results.json) |
| single19_visual_geo_gate_expanded | zero / seed=43 / metrics.score | 13.979222 | [JSON](single19_visual_geo_gate_expanded/results.json) |
| single19_visual_geo_gate_expanded | visual / seed=43 / metrics.score | 13.921627 | [JSON](single19_visual_geo_gate_expanded/results.json) |
| single19_visual_geo_gate_expanded | zero / seed=44 / metrics.score | 13.751480 | [JSON](single19_visual_geo_gate_expanded/results.json) |
| single19_visual_geo_gate_expanded | visual / seed=44 / metrics.score | 13.938001 | [JSON](single19_visual_geo_gate_expanded/results.json) |
| single19_visual_geo_gate_expanded | zero / seed=45 / metrics.score | 13.873063 | [JSON](single19_visual_geo_gate_expanded/results.json) |
| single19_visual_geo_gate_expanded | visual / seed=45 / metrics.score | 13.706467 | [JSON](single19_visual_geo_gate_expanded/results.json) |
| single19_visual_geometry_aux | zero / seed=42 / metrics.score | 13.325875 | [JSON](single19_visual_geometry_aux/results.json) |
| single19_visual_geometry_aux | aux / seed=42 / metrics.score | 13.263160 | [JSON](single19_visual_geometry_aux/results.json) |
| single19_visual_geometry_aux | zero / seed=43 / metrics.score | 13.619748 | [JSON](single19_visual_geometry_aux/results.json) |
| single19_visual_geometry_aux | aux / seed=43 / metrics.score | 13.384980 | [JSON](single19_visual_geometry_aux/results.json) |
| aesthetic_expanded_comparison | Числовой score не извлечён; смотреть источник | — | [JSON](aesthetic_expanded_comparison.json) |
| base_stat_fusion_epoch1_comparison | results.baseline.cross_calibrated.score | 13.994054 | [JSON](base_stat_fusion_epoch1_comparison.json) |
| base_stat_fusion_epoch1_comparison | results.baseline.same_rows_tuned.score | 14.224991 | [JSON](base_stat_fusion_epoch1_comparison.json) |
| base_stat_fusion_epoch1_comparison | results.candidate.cross_calibrated.score | 14.037025 | [JSON](base_stat_fusion_epoch1_comparison.json) |
| base_stat_fusion_epoch1_comparison | results.candidate.same_rows_tuned.score | 14.253252 | [JSON](base_stat_fusion_epoch1_comparison.json) |
| base_stat_fusion_epoch2_comparison | results.baseline.cross_calibrated.score | 13.994054 | [JSON](base_stat_fusion_epoch2_comparison.json) |
| base_stat_fusion_epoch2_comparison | results.baseline.same_rows_tuned.score | 14.224991 | [JSON](base_stat_fusion_epoch2_comparison.json) |
| base_stat_fusion_epoch2_comparison | results.candidate.cross_calibrated.score | 13.979711 | [JSON](base_stat_fusion_epoch2_comparison.json) |
| base_stat_fusion_epoch2_comparison | results.candidate.same_rows_tuned.score | 14.269774 | [JSON](base_stat_fusion_epoch2_comparison.json) |
| colab_reproduction_comparison | Числовой score не извлечён; смотреть источник | — | [JSON](colab_reproduction_comparison.json) |
| fp32_colab_comparison | Числовой score не извлечён; смотреть источник | — | [JSON](fp32_colab_comparison.json) |
| local_reproduction_comparison | Числовой score не извлечён; смотреть источник | — | [JSON](local_reproduction_comparison.json) |
| single19_convnext_large_comparison | results.baseline.cross_calibrated.score | 14.288070 | [JSON](single19_convnext_large_comparison.json) |
| single19_convnext_large_comparison | results.baseline.same_rows_tuned.score | 14.464500 | [JSON](single19_convnext_large_comparison.json) |
| single19_convnext_large_comparison | results.candidate.cross_calibrated.score | 13.968869 | [JSON](single19_convnext_large_comparison.json) |
| single19_convnext_large_comparison | results.candidate.same_rows_tuned.score | 14.231265 | [JSON](single19_convnext_large_comparison.json) |
| single19_metric_rank_comparison | Числовой score не извлечён; смотреть источник | — | [JSON](single19_metric_rank_comparison.json) |

</details>

<details>
<summary>DINO — 56 записей результатов/сравнений</summary>

| Эксперимент | Вариант / seed / поле метрики | Score | Источник |
| --- | --- | ---: | --- |
| dino_asinh_expanded | selected / seed=42 / metrics.score | 13.198115 | [JSON](dino_asinh_expanded/results.json) |
| dino_asinh_expanded | selected / seed=43 / metrics.score | 13.456323 | [JSON](dino_asinh_expanded/results.json) |
| dino_asinh_expanded_control | selected / seed=42 / metrics.score | 13.220605 | [JSON](dino_asinh_expanded_control/results.json) |
| dino_asinh_expanded_control | selected / seed=43 / metrics.score | 13.130486 | [JSON](dino_asinh_expanded_control/results.json) |
| dino_asinh_expanded_control_extra | selected / seed=44 / metrics.score | 13.508915 | [JSON](dino_asinh_expanded_control_extra/results.json) |
| dino_asinh_expanded_control_extra | selected / seed=45 / metrics.score | 13.436902 | [JSON](dino_asinh_expanded_control_extra/results.json) |
| dino_asinh_expanded_extra | selected / seed=44 / metrics.score | 13.292251 | [JSON](dino_asinh_expanded_extra/results.json) |
| dino_asinh_expanded_extra | selected / seed=45 / metrics.score | 13.626208 | [JSON](dino_asinh_expanded_extra/results.json) |
| dino_asinh_geometry | selected / seed=42 / metrics.score | 13.586080 | [JSON](dino_asinh_geometry/results.json) |
| dino_asinh_geometry | selected / seed=43 / metrics.score | 13.234233 | [JSON](dino_asinh_geometry/results.json) |
| dino_expanded_geonorm | selected / seed=42 / metrics.score | 13.347188 | [JSON](dino_expanded_geonorm/results.json) |
| dino_expanded_geonorm | selected / seed=43 / metrics.score | 13.162003 | [JSON](dino_expanded_geonorm/results.json) |
| dino_patchmax_screen | selected / seed=42 / metrics.score | 12.695682 | [JSON](dino_patchmax_screen/results.json) |
| dino_patchmax_screen | selected / seed=43 / metrics.score | 13.077470 | [JSON](dino_patchmax_screen/results.json) |
| dino_quality_bounds5 | selected / seed=42 / metrics.score | 13.163266 | [JSON](dino_quality_bounds5/results.json) |
| dino_quality_bounds5 | selected / seed=43 / metrics.score | 13.128799 | [JSON](dino_quality_bounds5/results.json) |
| dino_quality_bounds_control | selected / seed=42 / metrics.score | 13.355561 | [JSON](dino_quality_bounds_control/results.json) |
| dino_quality_bounds_control | selected / seed=43 / metrics.score | 13.190331 | [JSON](dino_quality_bounds_control/results.json) |
| dino_screen_backbone_control_extra_seeds | selected / seed=44 / metrics.score | 13.177087 | [JSON](dino_screen_backbone_control_extra_seeds/results.json) |
| dino_screen_backbone_control_extra_seeds | selected / seed=45 / metrics.score | 13.044018 | [JSON](dino_screen_backbone_control_extra_seeds/results.json) |
| dino_screen_geonorm | selected / seed=42 / metrics.score | 13.398267 | [JSON](dino_screen_geonorm/results.json) |
| dino_screen_geonorm | selected / seed=43 / metrics.score | 13.358396 | [JSON](dino_screen_geonorm/results.json) |
| dino_screen_mixup | selected / seed=42 / metrics.score | 13.456168 | [JSON](dino_screen_mixup/results.json) |
| dino_screen_mixup | selected / seed=43 / metrics.score | 13.031577 | [JSON](dino_screen_mixup/results.json) |
| dinol518_fusion_control_extra | selected / seed=44 / metrics.score | 13.558613 | [JSON](dinol518_fusion_control_extra/results.json) |
| dinol518_fusion_control_extra | selected / seed=45 / metrics.score | 13.122534 | [JSON](dinol518_fusion_control_extra/results.json) |
| dinol518_pca_catboost_control | 0 / seed=None / metrics.score | 12.775693 | [JSON](dinol518_pca_catboost_control/results.json) |
| dinol518_pca_catboost_control | 1 / seed=None / metrics.score | 12.729913 | [JSON](dinol518_pca_catboost_control/results.json) |
| dinol518_raw_catboost | 0 / seed=None / metrics.score | 13.222212 | [JSON](dinol518_raw_catboost/results.json) |
| dinol518_raw_catboost | 1 / seed=None / metrics.score | 13.025380 | [JSON](dinol518_raw_catboost/results.json) |
| dinol518_separate_fusion_norm | selected / seed=42 / metrics.score | 13.454222 | [JSON](dinol518_separate_fusion_norm/results.json) |
| dinol518_separate_fusion_norm | selected / seed=43 / metrics.score | 13.498330 | [JSON](dinol518_separate_fusion_norm/results.json) |
| dinol518_separate_fusion_norm_extra | selected / seed=44 / metrics.score | 13.312933 | [JSON](dinol518_separate_fusion_norm_extra/results.json) |
| dinol518_separate_fusion_norm_extra | selected / seed=45 / metrics.score | 13.172661 | [JSON](dinol518_separate_fusion_norm_extra/results.json) |
| dinolreg518_four_views_train | selected / seed=42 / metrics.score | 13.372556 | [JSON](dinolreg518_four_views_train/results.json) |
| dinolreg518_four_views_train | selected / seed=43 / metrics.score | 13.358653 | [JSON](dinolreg518_four_views_train/results.json) |
| dinolreg518_no_pca_logistic | 0 / seed=None / metrics.score | 13.032639 | [JSON](dinolreg518_no_pca_logistic/results.json) |
| dinolreg518_no_pca_logistic | 1 / seed=None / metrics.score | 12.886954 | [JSON](dinolreg518_no_pca_logistic/results.json) |
| dinolreg518_no_pca_logistic | 2 / seed=None / metrics.score | 12.309004 | [JSON](dinolreg518_no_pca_logistic/results.json) |
| dinolreg518_pca_logistic_control | 0 / seed=None / metrics.score | 12.480019 | [JSON](dinolreg518_pca_logistic_control/results.json) |
| dinolreg518_pca_logistic_control | 1 / seed=None / metrics.score | 12.285067 | [JSON](dinolreg518_pca_logistic_control/results.json) |
| dinolreg518_pca_logistic_control | 2 / seed=None / metrics.score | 11.548685 | [JSON](dinolreg518_pca_logistic_control/results.json) |
| dinolreg518_quality_balanced | selected / seed=42 / metrics.score | 12.958551 | [JSON](dinolreg518_quality_balanced/results.json) |
| dinolreg518_quality_balanced | selected / seed=43 / metrics.score | 12.976364 | [JSON](dinolreg518_quality_balanced/results.json) |
| dinolreg518_query_head | selected / seed=42 / metrics.score | 13.195138 | [JSON](dinolreg518_query_head/results.json) |
| dinolreg518_query_head | selected / seed=43 / metrics.score | 12.912596 | [JSON](dinolreg518_query_head/results.json) |
| dinolreg518_robust_gce | selected / seed=42 / metrics.score | 13.433039 | [JSON](dinolreg518_robust_gce/results.json) |
| dinolreg518_robust_gce | selected / seed=43 / metrics.score | 13.112367 | [JSON](dinolreg518_robust_gce/results.json) |
| dinolreg518_standardization_control_extra | selected / seed=44 / metrics.score | 13.558613 | [JSON](dinolreg518_standardization_control_extra/results.json) |
| dinolreg518_standardization_control_extra | selected / seed=45 / metrics.score | 13.122534 | [JSON](dinolreg518_standardization_control_extra/results.json) |
| dinolreg518_standardization_extra | selected / seed=44 / metrics.score | 13.364474 | [JSON](dinolreg518_standardization_extra/results.json) |
| dinolreg518_standardization_extra | selected / seed=45 / metrics.score | 13.563110 | [JSON](dinolreg518_standardization_extra/results.json) |
| dinolreg518_visual_standardization | selected / seed=42 / metrics.score | 13.429477 | [JSON](dinolreg518_visual_standardization/results.json) |
| dinolreg518_visual_standardization | selected / seed=43 / metrics.score | 13.516287 | [JSON](dinolreg518_visual_standardization/results.json) |
| dinolreg_multilayer_control | selected / seed=42 / metrics.score | 12.765026 | [JSON](dinolreg_multilayer_control/results.json) |
| dinolreg_multilayer_control | selected / seed=43 / metrics.score | 13.153508 | [JSON](dinolreg_multilayer_control/results.json) |
| dinolreg_multilayer_probe | selected / seed=42 / metrics.score | 13.031226 | [JSON](dinolreg_multilayer_probe/results.json) |
| dinolreg_multilayer_probe | selected / seed=43 / metrics.score | 13.095559 | [JSON](dinolreg_multilayer_probe/results.json) |
| dinolreg_patchstd_screen | selected / seed=42 / metrics.score | 13.351007 | [JSON](dinolreg_patchstd_screen/results.json) |
| dinolreg_patchstd_screen | selected / seed=43 / metrics.score | 13.158084 | [JSON](dinolreg_patchstd_screen/results.json) |
| dinolreg_pca_catboost | 0 / seed=None / metrics.score | 12.803607 | [JSON](dinolreg_pca_catboost/results.json) |
| dinolreg_pca_catboost | 1 / seed=None / metrics.score | 12.840967 | [JSON](dinolreg_pca_catboost/results.json) |
| dinov2_giant_screen | selected / seed=42 / metrics.score | 13.222183 | [JSON](dinov2_giant_screen/results.json) |
| dinov2_giant_screen | selected / seed=43 / metrics.score | 13.220043 | [JSON](dinov2_giant_screen/results.json) |
| dinov2_lreg336_screen_v1 | images_only / seed=42 / metrics.score | 12.078669 | [JSON](dinov2_lreg336_screen_v1/results.json) |
| dinov2_lreg336_screen_v1 | selected / seed=42 / metrics.score | 13.337997 | [JSON](dinov2_lreg336_screen_v1/results.json) |
| dinov2_lreg336_screen_v1 | images_only / seed=43 / metrics.score | 12.190280 | [JSON](dinov2_lreg336_screen_v1/results.json) |
| dinov2_lreg336_screen_v1 | selected / seed=43 / metrics.score | 13.285052 | [JSON](dinov2_lreg336_screen_v1/results.json) |
| dinov2_lreg518_screen_v1 | images_only / seed=42 / metrics.score | 12.829423 | [JSON](dinov2_lreg518_screen_v1/results.json) |
| dinov2_lreg518_screen_v1 | selected / seed=42 / metrics.score | 13.256482 | [JSON](dinov2_lreg518_screen_v1/results.json) |
| dinov2_lreg518_screen_v1 | images_only / seed=43 / metrics.score | 13.147991 | [JSON](dinov2_lreg518_screen_v1/results.json) |
| dinov2_lreg518_screen_v1 | selected / seed=43 / metrics.score | 13.491898 | [JSON](dinov2_lreg518_screen_v1/results.json) |
| dinov3_384_groups | base / seed=42 / metrics.score | 13.241520 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base_tri / seed=42 / metrics.score | 13.339667 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base_render / seed=42 / metrics.score | 13.577249 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base_topology / seed=42 / metrics.score | 13.106105 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base_local / seed=42 / metrics.score | 13.441656 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base_ratio / seed=42 / metrics.score | 13.164833 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base / seed=43 / metrics.score | 13.361294 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base_tri / seed=43 / metrics.score | 13.102931 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base_render / seed=43 / metrics.score | 13.144117 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base_topology / seed=43 / metrics.score | 13.090273 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base_local / seed=43 / metrics.score | 13.037043 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_groups | base_ratio / seed=43 / metrics.score | 13.093536 | [JSON](dinov3_384_groups/results.json) |
| dinov3_384_metric_screen | selected / seed=42 / metrics.score | 13.675171 | [JSON](dinov3_384_metric_screen/results.json) |
| dinov3_384_metric_screen | selected / seed=43 / metrics.score | 13.402169 | [JSON](dinov3_384_metric_screen/results.json) |
| dinov3_384_screen_extra_seeds | selected / seed=44 / metrics.score | 13.258606 | [JSON](dinov3_384_screen_extra_seeds/results.json) |
| dinov3_384_screen_extra_seeds | selected / seed=45 / metrics.score | 13.307858 | [JSON](dinov3_384_screen_extra_seeds/results.json) |
| dinov3_384_screen_v1 | images_only / seed=42 / metrics.score | 13.266800 | [JSON](dinov3_384_screen_v1/results.json) |
| dinov3_384_screen_v1 | selected / seed=42 / metrics.score | 13.471348 | [JSON](dinov3_384_screen_v1/results.json) |
| dinov3_384_screen_v1 | images_only / seed=43 / metrics.score | 12.784386 | [JSON](dinov3_384_screen_v1/results.json) |
| dinov3_384_screen_v1 | selected / seed=43 / metrics.score | 13.631834 | [JSON](dinov3_384_screen_v1/results.json) |
| dinov3_descriptor_cls | selected / seed=42 / metrics.score | 13.329589 | [JSON](dinov3_descriptor_cls/results.json) |
| dinov3_descriptor_cls | selected / seed=43 / metrics.score | 13.209519 | [JSON](dinov3_descriptor_cls/results.json) |
| dinov3_descriptor_patches | selected / seed=42 / metrics.score | 13.149886 | [JSON](dinov3_descriptor_patches/results.json) |
| dinov3_descriptor_patches | selected / seed=43 / metrics.score | 12.823950 | [JSON](dinov3_descriptor_patches/results.json) |
| dinov3_kernel_ridge | 0 / seed=None / metrics.score | 12.636331 | [JSON](dinov3_kernel_ridge/results.json) |
| dinov3_kernel_ridge | 1 / seed=None / metrics.score | 12.805414 | [JSON](dinov3_kernel_ridge/results.json) |
| dinov3_kernel_ridge | 2 / seed=None / metrics.score | 11.463402 | [JSON](dinov3_kernel_ridge/results.json) |
| dinov3_pca_logistic | 0 / seed=None / metrics.score | 12.627894 | [JSON](dinov3_pca_logistic/results.json) |
| dinov3_pca_logistic | 1 / seed=None / metrics.score | 12.444457 | [JSON](dinov3_pca_logistic/results.json) |
| dinov3_pca_logistic | 2 / seed=None / metrics.score | 11.706544 | [JSON](dinov3_pca_logistic/results.json) |
| dinov3_screen_v1 | images_only / seed=42 / metrics.score | 12.993212 | [JSON](dinov3_screen_v1/results.json) |
| dinov3_screen_v1 | selected / seed=42 / metrics.score | 13.287190 | [JSON](dinov3_screen_v1/results.json) |
| dinov3_screen_v1 | images_only / seed=43 / metrics.score | 12.835982 | [JSON](dinov3_screen_v1/results.json) |
| dinov3_screen_v1 | selected / seed=43 / metrics.score | 13.016412 | [JSON](dinov3_screen_v1/results.json) |
| dinov3_view_relations | selected / seed=42 / metrics.score | 13.255594 | [JSON](dinov3_view_relations/results.json) |
| dinov3_view_relations | selected / seed=43 / metrics.score | 13.361506 | [JSON](dinov3_view_relations/results.json) |
| dinov3_view_relations_control | selected / seed=42 / metrics.score | 13.298397 | [JSON](dinov3_view_relations_control/results.json) |
| dinov3_view_relations_control | selected / seed=43 / metrics.score | 13.415749 | [JSON](dinov3_view_relations_control/results.json) |
| knn_dino_screen | metrics.score | 11.131943 | [JSON](knn_dino_screen/results.json) |
| dino_geonorm_full_comparison | results.baseline.cross_calibrated.score | 13.758287 | [JSON](dino_geonorm_full_comparison.json) |
| dino_geonorm_full_comparison | results.baseline.same_rows_tuned.score | 13.998934 | [JSON](dino_geonorm_full_comparison.json) |
| dino_geonorm_full_comparison | results.candidate.cross_calibrated.score | 13.833645 | [JSON](dino_geonorm_full_comparison.json) |
| dino_geonorm_full_comparison | results.candidate.same_rows_tuned.score | 14.071898 | [JSON](dino_geonorm_full_comparison.json) |
| dinov2_allblocks_epoch2_comparison | results.baseline.cross_calibrated.score | 13.994054 | [JSON](dinov2_allblocks_epoch2_comparison.json) |
| dinov2_allblocks_epoch2_comparison | results.baseline.same_rows_tuned.score | 14.224991 | [JSON](dinov2_allblocks_epoch2_comparison.json) |
| dinov2_allblocks_epoch2_comparison | results.candidate.cross_calibrated.score | 13.983090 | [JSON](dinov2_allblocks_epoch2_comparison.json) |
| dinov2_allblocks_epoch2_comparison | results.candidate.same_rows_tuned.score | 14.195983 | [JSON](dinov2_allblocks_epoch2_comparison.json) |
| dinov2_allblocks_final_comparison | results.baseline.cross_calibrated.score | 13.994054 | [JSON](dinov2_allblocks_final_comparison.json) |
| dinov2_allblocks_final_comparison | results.baseline.same_rows_tuned.score | 14.224991 | [JSON](dinov2_allblocks_final_comparison.json) |
| dinov2_allblocks_final_comparison | results.candidate.cross_calibrated.score | 13.954739 | [JSON](dinov2_allblocks_final_comparison.json) |
| dinov2_allblocks_final_comparison | results.candidate.same_rows_tuned.score | 14.293259 | [JSON](dinov2_allblocks_final_comparison.json) |
| dinov2_finetune_epoch1_comparison | results.baseline.cross_calibrated.score | 13.717273 | [JSON](dinov2_finetune_epoch1_comparison.json) |
| dinov2_finetune_epoch1_comparison | results.baseline.same_rows_tuned.score | 13.960618 | [JSON](dinov2_finetune_epoch1_comparison.json) |
| dinov2_finetune_epoch1_comparison | results.candidate.cross_calibrated.score | 13.777206 | [JSON](dinov2_finetune_epoch1_comparison.json) |
| dinov2_finetune_epoch1_comparison | results.candidate.same_rows_tuned.score | 13.958955 | [JSON](dinov2_finetune_epoch1_comparison.json) |
| dinov2_finetune_epoch2_comparison | results.baseline.cross_calibrated.score | 13.717273 | [JSON](dinov2_finetune_epoch2_comparison.json) |
| dinov2_finetune_epoch2_comparison | results.baseline.same_rows_tuned.score | 13.960618 | [JSON](dinov2_finetune_epoch2_comparison.json) |
| dinov2_finetune_epoch2_comparison | results.candidate.cross_calibrated.score | 13.995951 | [JSON](dinov2_finetune_epoch2_comparison.json) |
| dinov2_finetune_epoch2_comparison | results.candidate.same_rows_tuned.score | 14.198799 | [JSON](dinov2_finetune_epoch2_comparison.json) |
| dinov2_finetune_final_comparison | results.baseline.cross_calibrated.score | 13.994054 | [JSON](dinov2_finetune_final_comparison.json) |
| dinov2_finetune_final_comparison | results.baseline.same_rows_tuned.score | 14.224991 | [JSON](dinov2_finetune_final_comparison.json) |
| dinov2_finetune_final_comparison | results.candidate.cross_calibrated.score | 14.081487 | [JSON](dinov2_finetune_final_comparison.json) |
| dinov2_finetune_final_comparison | results.candidate.same_rows_tuned.score | 14.250477 | [JSON](dinov2_finetune_final_comparison.json) |
| dinov2_local_comparison | results.baseline.cross_calibrated.score | 13.717273 | [JSON](dinov2_local_comparison.json) |
| dinov2_local_comparison | results.baseline.same_rows_tuned.score | 13.960618 | [JSON](dinov2_local_comparison.json) |
| dinov2_local_comparison | results.candidate.cross_calibrated.score | 13.734533 | [JSON](dinov2_local_comparison.json) |
| dinov2_local_comparison | results.candidate.same_rows_tuned.score | 14.010277 | [JSON](dinov2_local_comparison.json) |
| dinov2_resolution_comparison | results.baseline.cross_calibrated.score | 13.717273 | [JSON](dinov2_resolution_comparison.json) |
| dinov2_resolution_comparison | results.baseline.same_rows_tuned.score | 13.960618 | [JSON](dinov2_resolution_comparison.json) |
| dinov2_resolution_comparison | results.candidate.cross_calibrated.score | 13.881448 | [JSON](dinov2_resolution_comparison.json) |
| dinov2_resolution_comparison | results.candidate.same_rows_tuned.score | 14.087544 | [JSON](dinov2_resolution_comparison.json) |
| dinov2_stat_bce_comparison | results.baseline.cross_calibrated.score | 13.994054 | [JSON](dinov2_stat_bce_comparison.json) |
| dinov2_stat_bce_comparison | results.baseline.same_rows_tuned.score | 14.224991 | [JSON](dinov2_stat_bce_comparison.json) |
| dinov2_stat_bce_comparison | results.candidate.cross_calibrated.score | 13.717273 | [JSON](dinov2_stat_bce_comparison.json) |
| dinov2_stat_bce_comparison | results.candidate.same_rows_tuned.score | 13.960618 | [JSON](dinov2_stat_bce_comparison.json) |
| dinov2_stat_metric_comparison | results.baseline.cross_calibrated.score | 13.994054 | [JSON](dinov2_stat_metric_comparison.json) |
| dinov2_stat_metric_comparison | results.baseline.same_rows_tuned.score | 14.224991 | [JSON](dinov2_stat_metric_comparison.json) |
| dinov2_stat_metric_comparison | results.candidate.cross_calibrated.score | 13.702114 | [JSON](dinov2_stat_metric_comparison.json) |
| dinov2_stat_metric_comparison | results.candidate.same_rows_tuned.score | 13.925853 | [JSON](dinov2_stat_metric_comparison.json) |
| dinov3_screen_comparison | Числовой score не извлечён; смотреть источник | — | [JSON](dinov3_screen_comparison.json) |

</details>

## Каталоги обученных моделей и служебных smoke-прогонов

| Каталог | Config | History | OOF файлов |
| --- | --- | --- | ---: |
| [experiments/baseline_and_other/models/models](../models/) | False | False | 5 |
| [experiments/tabular/models/models_base_no_stat_control_smoke](../experiments/tabular/models/models_base_no_stat_control_smoke) | True | False | 0 |
| [experiments/tabular/models/models_base_stat_fusion](../experiments/tabular/models/models_base_stat_fusion) | True | True | 1 |
| [experiments/tabular/models/models_base_stat_fusion_smoke](../experiments/tabular/models/models_base_stat_fusion_smoke) | True | False | 0 |
| [experiments/tabular/models/models_cat2](../experiments/tabular/models/models_cat2) | False | False | 1 |
| [experiments/clip/models/models_clip_shaded12_finetune](../experiments/clip/models/models_clip_shaded12_finetune) | True | True | 1 |
| [experiments/clip/models/models_clip_shaded12_smoke](../experiments/clip/models/models_clip_shaded12_smoke) | True | False | 0 |
| [experiments/clip/models/models_clip_shaded_bce](../experiments/clip/models/models_clip_shaded_bce) | True | True | 1 |
| [experiments/clip/models/models_clip_shaded_finetune](../experiments/clip/models/models_clip_shaded_finetune) | True | True | 1 |
| [experiments/clip/models/models_clip_shaded_gradient_smoke](../experiments/clip/models/models_clip_shaded_gradient_smoke) | True | False | 0 |
| [experiments/geometry/models/models_dgcnn_finetune_gate](../experiments/geometry/models/models_dgcnn_finetune_gate) | True | True | 1 |
| [experiments/dino/models/models_dinov2_allblocks](../experiments/dino/models/models_dinov2_allblocks) | True | True | 1 |
| [experiments/dino/models/models_dinov2_allblocks_smoke](../experiments/dino/models/models_dinov2_allblocks_smoke) | True | False | 0 |
| [experiments/dino/models/models_dinov2_b336_linear](../experiments/dino/models/models_dinov2_b336_linear) | True | True | 1 |
| [experiments/dino/models/models_dinov2_b518_bce](../experiments/dino/models/models_dinov2_b518_bce) | True | True | 1 |
| [experiments/dino/models/models_dinov2_b518_linear](../experiments/dino/models/models_dinov2_b518_linear) | True | True | 1 |
| [experiments/dino/models/models_dinov2_finetune](../experiments/dino/models/models_dinov2_finetune) | True | True | 1 |
| [experiments/dino/models/models_dinov2_finetune_smoke](../experiments/dino/models/models_dinov2_finetune_smoke) | True | False | 0 |
| [experiments/dino/models/models_dinov2_finetune_update_smoke](../experiments/dino/models/models_dinov2_finetune_update_smoke) | True | False | 0 |
| [experiments/dino/models/models_dinov2_geonorm_bce](../experiments/dino/models/models_dinov2_geonorm_bce) | True | True | 1 |
| [experiments/dino/models/models_dinov2_geonorm_control](../experiments/dino/models/models_dinov2_geonorm_control) | True | True | 1 |
| [experiments/dino/models/models_dinov2_local_bce](../experiments/dino/models/models_dinov2_local_bce) | True | True | 1 |
| [experiments/dino/models/models_dinov2_stat_bce](../experiments/dino/models/models_dinov2_stat_bce) | True | True | 1 |
| [experiments/dino/models/models_dinov2_stat_metric](../experiments/dino/models/models_dinov2_stat_metric) | True | True | 1 |
| [experiments/dino/models/models_dinov3_bce](../experiments/dino/models/models_dinov3_bce) | True | True | 1 |
| [experiments/dino/models/models_dinov3_finetune](../experiments/dino/models/models_dinov3_finetune) | True | False | 0 |
| [experiments/dino/models/models_dinov3_finetune_smoke](../experiments/dino/models/models_dinov3_finetune_smoke) | True | False | 0 |
| [experiments/image_backbones/models/models_effnet](../experiments/image_backbones/models/models_effnet) | False | False | 4 |
| [experiments/geometry/models/models_geometry_logloss](../experiments/geometry/models/models_geometry_logloss) | False | False | 1 |
| [experiments/geometry/models/models_meshnet_gate](../experiments/geometry/models/models_meshnet_gate) | True | True | 0 |
| [models_research](../models_research/) | False | False | 0 |
| [experiments/baseline_and_other/models/models_runA](../experiments/baseline_and_other/models/models_runA) | False | False | 5 |
| [experiments/ensembles/models/models_runB](../experiments/ensembles/models/models_runB) | False | False | 5 |
| [experiments/siglip/models/models_siglip2_bce_fold1_v1](../experiments/siglip/models/models_siglip2_bce_fold1_v1) | True | True | 1 |
| [experiments/siglip/models/models_siglip2_finetune](../experiments/siglip/models/models_siglip2_finetune) | True | True | 1 |
| [experiments/siglip/models/models_siglip2_finetune_smoke](../experiments/siglip/models/models_siglip2_finetune_smoke) | True | False | 0 |
| [experiments/siglip/models/models_siglip2_fullblocks](../experiments/siglip/models/models_siglip2_fullblocks) | True | True | 1 |
| [experiments/siglip/models/models_siglip2_fullblocks_smoke](../experiments/siglip/models/models_siglip2_fullblocks_smoke) | True | False | 0 |
| [experiments/siglip/models/models_siglip2_metric_finetune_v1](../experiments/siglip/models/models_siglip2_metric_finetune_v1) | True | True | 1 |
| [experiments/siglip/models/models_siglip2_metric_smoke_v1](../experiments/siglip/models/models_siglip2_metric_smoke_v1) | True | False | 0 |
| [experiments/siglip/models/models_siglip2_metric_smoke_v2](../experiments/siglip/models/models_siglip2_metric_smoke_v2) | True | False | 0 |
| [experiments/siglip/models/models_siglip2_metric_smoke_v3](../experiments/siglip/models/models_siglip2_metric_smoke_v3) | True | False | 0 |
| [experiments/siglip/models/models_siglip2_rank_head_v1](../experiments/siglip/models/models_siglip2_rank_head_v1) | True | True | 1 |
| [experiments/siglip/models/models_siglip2_so400m_bce](../experiments/siglip/models/models_siglip2_so400m_bce) | True | True | 1 |
| [experiments/ensembles/models/models_stacking](../experiments/ensembles/models/models_stacking) | False | False | 2 |
| [experiments/tabular/models/models_stat_v1](../models_stat_v1/) | False | False | 1 |
| [experiments/geometry/models/models_topology](../experiments/geometry/models/models_topology) | False | False | 1 |
| [experiments/geometry/models/models_topology_logloss](../experiments/geometry/models/models_topology_logloss) | False | False | 1 |
| [experiments/baseline_and_other/models/models_v8](../experiments/baseline_and_other/models/models_v8) | False | False | 1 |

Полнота: 219 записей results/comparison и 49 корневых model-каталогов. Это не число независимых гипотез: сравнения и seed-повторы связаны исходными идентификаторами. Остальные форматы и logs-only запуски перечислены в [инвентаре](experiment_inventory.csv); их результат автоматически не выдумывается.

## Дополненные CPU-проверки текущей кампании

| ID | Состояние | Свидетельство |
| --- | --- | --- |
| `single19_fcgf_cpu` | **blocked**, CPU-проверка завершена | 8 meshes; score не измерялся, native/GPU не проверены. [Карточка](single19_fcgf_cpu/experiment.json), [результат](single19_fcgf_cpu/decision.json) |
| `single19_pointmamba_cpu` | **blocked**, CPU-проверка завершена | 8 meshes; score не измерялся, native/GPU не проверены. [Карточка](single19_pointmamba_cpu/experiment.json), [результат](single19_pointmamba_cpu/decision.json) |
| `single19_ptv3_cpu` | **blocked**, CPU-проверка завершена | 8 meshes; score не измерялся, native/GPU не проверены. [Карточка](single19_ptv3_cpu/experiment.json), [результат](single19_ptv3_cpu/decision.json) |

Point-SAM v2: [повторный независимый аудит](single19_pointsam_t4_smoke_package_v2_independent_reaudit.json) прошёл; T4 forward ещё не выполнялся.

## Выбор улучшений для бленда — 2026-09-07

`20260907_blend_evidence_review_r01`: обзор 219 зарегистрированных результатов и пяти LB-артефактов завершён; выполнена одинаковая cached-проверка восьми рецептов. [Карточка](../experiments/ensembles/reports/20260907_blend_evidence_review_r01/experiment.json), [обзор](../experiments/ensembles/reports/20260907_blend_evidence_review_r01/README.md).

`20260907_blend_selection_fold0_r01`: **historical / completed**, fixed 50/50 SigLIP+DINO baseline **14.370635**; normal-reflection **14.413551** (+0.042915, 3/3 части положительны), DINO allblocks **14.418960** (+0.048325, 2/3), +10% stat **14.409456** (+0.038821, 2/3). Все conditional CI включают 0; automatic advance=false. Приоритет подтверждения: reflection → allblocks → stat. [Карточка](../experiments/ensembles/reports/20260907_blend_selection_fold0_r01/experiment.json), [первичные результаты](../experiments/ensembles/reports/20260907_blend_selection_fold0_r01/results.json). Текущий LB-рецепт сохранён.

## Формула и новые сабмиты — 2026-09-07

[Декомпозиция и план](../experiments/ensembles/reports/20260907_metric_decomposition_r01/README.md): проверены F1, supports, TP/FP/FN и label consistency. Binary forcing quality ухудшает все8 рецептов.

| ID | Статус | Итог |
|---|---|---|
| `20260907_fullrefit_stat_pair_r01` | completed | stat10 **14.409456**, +.038821; stat05 **14.329862**, отклонён. [Карточка](../experiments/ensembles/reports/20260907_fullrefit_stat_pair_r01/experiment.json) |
| `20260907_stat10_defects_only_r01` | completed | **14.389713**, +.019077; quality LB baseline сохранён. [Карточка](../experiments/ensembles/reports/20260907_stat10_defects_only_r01/experiment.json) |
| `20260907_label_semantics_plan_r01` | prepared | Quality/noisy/simple-lowpoly/open-set hypotheses, обучение не запускалось. [План](../experiments/ensembles/reports/20260907_label_semantics_plan_r01/README.md) |

Новые CSV подготовлены локально, на платформу не отправлялись; их LB неизвестен.

## LB обновление — 07.09.2026 01:05 MSK

| Вариант | LB пользователя | Δ к прежнему лучшему 14.577610 | Решение |
|---|---:|---:|---|
| stat10 во всех каналах | 14.517882132039732 | −0.059727688 | Не выбирать |
| stat10 только для дефектов, прежний quality | **14.583071180279628** | **+0.005461360** | Текущий лучший записанный LB |

[Первый результат](../experiments/ensembles/reports/20260907_fullrefit_stat_pair_r01/leaderboard_result.json), [второй результат](../experiments/ensembles/reports/20260907_stat10_defects_only_r01/leaderboard_result.json). CSV SHA256 проверены. Десять defect-столбцов двух отправок побитово одинаковы; отличаются ровно4 quality-решения (stat10-all переключает0→1). Поэтому при одинаковой платформенной выборке разница score −0.065189048 между ними полностью относится к quality: ΔF1_quality=−0.006518905. Без test labels не определяем правильность отдельных4 объектов. Малый прирост лучшего CSV не является доказательством устойчивой статистической значимости.

## Двухэтапный quality — 2026-09-07

`20260907_quality_two_stage_fold0_r01`: prepared. Quality из named defect probabilities; logistic/CatBoost, defects-only и hybrid с прямым quality, disjoint meta-fit/calibration/held, seeds42/43. Все defect-решения фиксированы. [Карточка](../experiments/ensembles/reports/20260907_quality_two_stage_fold0_r01/experiment.json). Первичный hybrid-only r01 завершён и заменён отдельным corrected r02; не является независимой репликацией.

`20260907_quality_two_stage_fold0_r02`: **rejected / completed** для продвижения. Чистые defects→quality Logistic/CatBoost хуже контроля на обоих seeds. Augmented CatBoost mean Δscore+.038607, но [−.010391,+.087606] по seeds и оба95%CI включают0. Все дефекты фиксированы; текущее LB решение сохранено. [Карточка](../experiments/ensembles/reports/20260907_quality_two_stage_fold0_r02/experiment.json), [результаты и вывод](../experiments/ensembles/reports/20260907_quality_two_stage_fold0_r02/README.md).

## Stacking всех 11 целей — 2026-09-07

`20260907_full_oof_stacking_r01`: **rejected / completed**, 8964 full-OOF строк и 132 meta-модели. Исходный positional historical control в `results.json` недействителен из-за перестановки runB/geometry. Независимый пересчёт по именам источников даёт CatBoost Δscore **−0.062572 / −0.016416** для seeds42/43; paired95% CI `[−0.178533, 0.058218]` / `[−0.121591, 0.094683]`. Logistic существенно хуже. [Карточка](../experiments/ensembles/reports/20260907_full_oof_stacking_r01/experiment.json), [authoritative correction](../experiments/ensembles/reports/20260907_full_oof_stacking_r01/baseline_correction.json).

`20260907_current_full_stacking_fold0_r01`: **rejected / completed**, 3003 текущих fold0 OOF строк и 198 meta-моделей. Same-label Logistic: Δscore **+0.091942 / −0.034692**, mean `+0.028625`, conditional95% CI `[−0.103869, 0.176329]`; cross-label Logistic `−0.055317 / −0.250131`, CatBoost `+0.077622 / −0.119467`. Ни один метод не устойчив по двум seeds. [Карточка](../experiments/ensembles/reports/20260907_current_full_stacking_fold0_r01/experiment.json), [результаты](../experiments/ensembles/reports/20260907_current_full_stacking_fold0_r01/results.json).

## Полный OOF сильных компонентов — 2026-09-07

`20260907_strong_full_oof_queue_r01`: **historical/completed**, SigLIP and DINO OOF8964 each assembled; all newtraining stages exit0. [Карточка](../experiments/ensembles/reports/20260907_strong_full_oof_queue_r01/experiment.json).

`20260907_siglip_full_oof_fold2_s42_r01`: **historical / completed**;3epochs завершены, exit0. Лучший validation-selected score14.479082 (epoch2); не независимая оценка. [Карточка](../experiments/siglip/reports/20260907_siglip_full_oof_fold2_s42_r01/experiment.json).

`20260907_dino_full_oof_fold1_s42_r01`: **historical/completed**, 3epochs fine-tuning exit0. [Результаты](../experiments/dino/reports/20260907_dino_full_oof_fold1_s42_r01/results.json).

`20260907_dino_full_oof_fold2_s42_r01`: **historical/completed**, best ownfold validation-selected score14.421314 epoch3. [Карточка](../experiments/dino/reports/20260907_dino_full_oof_fold2_s42_r01/experiment.json).

`20260907_data_structure_audit_r03`: **historical / completed**. Raw-feature domain OOF AUC0.496757,95%CI[0.474082,0.517303]; correct aligned quality groups and cooccurrence lift. [Карточка](../experiments/ensembles/reports/20260907_data_structure_audit_r03/experiment.json).

## Находки по данным и quality calibration — 2026-09-07

Единый документ пользователя: [ANALYSIS.md](../ANALYSIS.md).

| ID | Статус | Вывод |
|---|---|---|
| `20260907_error_headroom_audit_r01` | historical/completed | Quality deficit2.663–3.134; truth-aware current-source oracle16.862/16.994, не достижимая модель. [Карточка](../experiments/ensembles/reports/20260907_error_headroom_audit_r01/experiment.json) |
| `20260907_semantic_error_audit_r01` | historical/completed |10 PNG просмотрены: thinness/faces не определяют дефекты; semantic exceptions, не доказанный label noise. [Карточка](../experiments/ensembles/reports/20260907_semantic_error_audit_r01/experiment.json) |
| `20260907_quality_calibration_stability_r01` | rejected/completed | Parameter consensus Δ+.297513/−.221797; vote+.268892/−.100404. Стабилизация частично подтверждена, устойчивого gain нет. [Карточка](../experiments/ensembles/reports/20260907_quality_calibration_stability_r01/experiment.json) |

Data-structure r01/r02 содержат invalid diagnostics, сохранены с INVALIDATED.json; использовать только r03.

`20260907_semantic_neighbors_audit_r01`: **historical/completed**. Exact frozen-neighbor audit, currentbaseline bothseeds. Missed good objects have only22–27%good among5SigLIP neighbors; within-predicted-good error AUC.604/.615. No measured score gain. [Карточка](../experiments/ensembles/reports/20260907_semantic_neighbors_audit_r01/experiment.json).

`20260907_simple_lowpoly_gate_r02`: **rejected/completed**, exact stat10-block gate,24tinyCPU models; Logistic Δ−.001913/0, CatBoost+.007040/−.003322, no stable improvement. r01 invalid (wrong baseline and calibration leakage); preserved, not used. [Карточка](../experiments/ensembles/reports/20260907_simple_lowpoly_gate_r02/experiment.json).

## Supervised reducers перед CatBoost — 2026-09-07

`20260907_supervised_pls_catboost_screen_r01`: **rejected/completed**. Joint frozen SigLIP+DINO, selected geometry, matched11-dimensional reducers: PLS **12.737743** против PCA **12.928243**, Δ−0.190501 на отдельном screen1021 после train1553/calibration500. [Карточка](../experiments/tabular/reports/20260907_supervised_pls_catboost_screen_r01/experiment.json), [результаты](../experiments/tabular/reports/20260907_supervised_pls_catboost_screen_r01/results.json).

`20260907_supervised_mlp_catboost_screen_r01`: **historical/completed**. Metric-weighted nonlinear bottleneck64 **13.109431** против matched PCA64 **12.909271**, Δ+0.200159; обе половины метрики выросли. Это лучше PCA, но ниже прежнего raw-embedding CatBoost13.274512, поэтому full refit/LB не выбран. [Карточка](../experiments/tabular/reports/20260907_supervised_mlp_catboost_screen_r01/experiment.json), [результаты](../experiments/tabular/reports/20260907_supervised_mlp_catboost_screen_r01/results.json).

## Быстрые проверки методов из отчёта — 2026-09-07

`20260907_render_view_anomaly_partialscale_r01`: **historical/completed**. Новый centroid/margin/fragmentation блок улучшил отдельный split-isolated feature screen для partial (.080514→.182708) и scale (.023592→.112245), поэтому был передан в независимую интеграцию. [Карточка](../experiments/tabular/reports/20260907_render_view_anomaly_partialscale_r01/experiment.json), [результаты](../experiments/tabular/reports/20260907_render_view_anomaly_partialscale_r01/results.json).

`20260907_render_anomaly_current_stack_partialscale_r01`: **rejected/completed**. В текущем сильном стеке тот же блок дал Δscore **−.210649/−.214790** на seeds42/43; fallback-контроль нулевого изменения прошёл. [Карточка](../experiments/ensembles/reports/20260907_render_anomaly_current_stack_partialscale_r01/experiment.json), [результаты](../experiments/ensembles/reports/20260907_render_anomaly_current_stack_partialscale_r01/results.json).

`20260907_textness_morphology_screen_r01`: **rejected/completed**. 52 morphology proxy features для textness/diagram/supports дали Δscore **−.014177/−.105272** (mean −.059724); это не OCR. Label-specific attention уже реализован в baseline, а historical query-head был хуже. [Карточка](../experiments/siglip/reports/20260907_textness_morphology_screen_r01/experiment.json), [аудит attention](../experiments/siglip/reports/20260907_textness_morphology_screen_r01/attention_duplicate_audit.md).

`20260907_flat_smooth_lowpoly_probe_r01` / `r02` / `r03`: **historical/completed**. r01 raw-index normals дал reverse AUC .694444; r02 welded normals — reverse AUC .734375; face-count-matched r03 дал expected-direction AUC **.751736**, AP **.793467**. Это маленький descriptive gate, поэтому запланирован только расширенный split-isolated expert. [r01](../experiments/geometry/reports/20260907_flat_smooth_lowpoly_probe_r01/experiment.json), [r02](../experiments/geometry/reports/20260907_flat_smooth_lowpoly_probe_r02/experiment.json), [r03](../experiments/geometry/reports/20260907_flat_smooth_lowpoly_probe_r03/experiment.json).

`20260907_flat_smooth_lowpoly_probe_r04`: **rejected/completed**. Expanded 96+96 face-matched gate не подтвердил r03: best AUC **.661296**, AP **.576163**. Обученный lowpoly expert не запускается. [Карточка](../experiments/geometry/reports/20260907_flat_smooth_lowpoly_probe_r04/experiment.json), [результаты](../experiments/geometry/reports/20260907_flat_smooth_lowpoly_probe_r04/results.json).

`20260907_exact_cgal_intersection_probe_r01`: **historical/completed**. Exact CGAL smoke прошёл; на raw data completed 11/12, один mesh invalid/duplicate face. Raw pair counts positive24–7460 и negative0–23083 перекрываются, поэтому count не продвигается как одиночный feature. [Карточка](../experiments/geometry/reports/20260907_exact_cgal_intersection_probe_r01/experiment.json), [результаты](../experiments/geometry/reports/20260907_exact_cgal_intersection_probe_r01/results.json).

`20260907_real_ocr_textness_probe_r01/r02`: **historical/completed**. Real Tesseract OCR подтверждён на заранее удвоенной выборке: r02 `character_count` AUC **.725369**, AP **.706155** на96+96, 192/192 calls successful. Продвигается только в split-isolated residual, не прямо в blend. [r01](../experiments/geometry/reports/20260907_real_ocr_textness_probe_r01/experiment.json), [r02](../experiments/geometry/reports/20260907_real_ocr_textness_probe_r02/experiment.json).

`20260907_ocr_residual_screen_r01`: **rejected/completed**. Cached real OCR на3074 fixed rows, matched residual: Δscore +.009740/+.089072, mean +.049406; gate+.15 не пройден. [Карточка](../experiments/siglip/reports/20260907_ocr_residual_screen_r01/experiment.json), [decision](../experiments/siglip/reports/20260907_ocr_residual_screen_r01/decision.json).

`20260907_ocr_abstract_only_ablation_r01`: **rejected/completed**. Замена только abstract-вероятности даёт +.017056/+.016109; OCR не добавляется в blend. [Карточка](../experiments/ensembles/reports/20260907_ocr_abstract_only_ablation_r01/experiment.json), [результаты](../experiments/ensembles/reports/20260907_ocr_abstract_only_ablation_r01/results.json).

## Геометрия относительно семантических соседей — 2026-09-07

`20260907_relative_geometry_features_r01`: completed CPU cache8964x108, fixed36raw columns, reference5961fold1/2, self0, fold0refs0. [Карточка](../experiments/geometry/reports/20260907_relative_geometry_features_r01/experiment.json).

`20260907_relative_geometry_head_r01`: **rejected/completed** CPU single-head comparison,8fixedepochs,seeds42/43. Δscore−.031082/+.127701 vs same-width zero108control; both95%CIs cross0. [Карточка](../experiments/siglip/reports/20260907_relative_geometry_head_r01/experiment.json).

`20260907_neighbor_quality_residual_r01`: **rejected/completed**, neighbor81 versus matched control77 quality head: Δ+.023181/−.028000; bothCIcross0,10defects fixed. [Карточка](../experiments/ensembles/reports/20260907_neighbor_quality_residual_r01/experiment.json).

`20260907_relative_geometry_features_fold1_r01`: completed, same108features, refs5999fold0/2, self0/heldfold1refs0. [Карточка](../experiments/geometry/reports/20260907_relative_geometry_features_fold1_r01/experiment.json).

`20260907_relative_geometry_head_fold1_r01`: **rejected / completed**; exact8epoch replication, seed42/43 Δscore−.003634/−.020311, оба95%CI включают0; прирост на другом fold не подтверждён. [Карточка](../experiments/siglip/reports/20260907_relative_geometry_head_fold1_r01/experiment.json).

`20260907_normal_structure_diagnostic_r01`: **historical / completed**, descriptive100objects/66fixedfeatures. Noisy morphology SMD после шести controls: density+1.184/coherence+1.044; F1 не измерен, нужен split-isolated model test. [Карточка](../experiments/image_backbones/reports/20260907_normal_structure_diagnostic_r01/experiment.json).

`20260907_normal_structure_confound_audit_r01`: **historical/completed**; occupancy correlation.8801; noisy density residual SMD1.184→.471 after area controls; no model/F1. [Карточка](../experiments/image_backbones/reports/20260907_normal_structure_confound_audit_r01/experiment.json).

`20260907_normal_structure_full_cache_r01`: **historical/completed**,8964×66 features, independentauditPASS. [Карточка](../experiments/image_backbones/reports/20260907_normal_structure_full_cache_r01/experiment.json).

`20260907_normal_structure_head_r01`: **rejected/completed**, Δscore+.021432/−.107447 both95%CIinclude0; independentauditPASS. [Карточка](../experiments/siglip/reports/20260907_normal_structure_head_r01/experiment.json).

`20260907_siglip_full_oof_diagnostics_r01`: **historical/completed**; full8964 SigLIP crosscal score14.189070 qF1.724101 defectF1.694806; calibrated probability drift and ownfold checkpoint selection caveat. [Карточка](../experiments/siglip/reports/20260907_siglip_full_oof_diagnostics_r01/experiment.json).

`20260907_strong_full_oof_stacking_r01`: **historical/completed**;198 classifiers. Δscore seeds42/43: same-labelLogistic+.038608/+.053191; cross-labelLogistic+.000497/−.003273; CB+.039040/+.009189. All95%CIs include0; exploratorysameLabelrefit, no confirmedgain. [Результаты](../experiments/ensembles/reports/20260907_strong_full_oof_stacking_r01/results.json).

`20260907_strong_stack_logistic_refit_r01`: **historical/completed**,11Logistic models fitall8964→669test, fullmetaOOFcalibration. Exploratory candidate; no newlocal/LBclaim. 101objects/108cells differfrombest (quality8). [Submission](../experiments/ensembles/reports/20260907_strong_stack_logistic_refit_r01/submission.csv), [аудит](../experiments/ensembles/reports/20260907_strong_stack_logistic_refit_r01/independent_audit.json).

**LB update07.09.2026 03:27 MSK:** `20260907_strong_stack_logistic_refit_r01` — **rejected**, user score **14.267863**, Δbest **-0.315208**. Best stat10-defects-only14.583071 remains. [Запись](../experiments/ensembles/reports/20260907_strong_stack_logistic_refit_r01/leaderboard_result.json).

`20260907_old_siglip_new_dino_stack_r01`: **historical/completed**, isolate newDINO meanfold1/2 test predictions insideunchanged learnedstack; oldSigLIPfixed. [Карточка](../experiments/ensembles/reports/20260907_old_siglip_new_dino_stack_r01/experiment.json).

`20260907_dino_fold12_test_inference_r01`: **historical/completed** GPU inference only, no retraining; ownheldreplay then669test/fold. [Карточка](../experiments/dino/reports/20260907_dino_fold12_test_inference_r01/experiment.json).

`20260907_old_siglip_new_dino_ablation_r01`: **historical/completed**, oldbestblend byte-exactcontrol; replaceDINOonly candidate669rows,86objects102cells changed. No scoreclaim. [Candidate](../experiments/ensembles/reports/20260907_old_siglip_new_dino_ablation_r01/candidate_old_siglip_new_dino.csv).

**LB07.09.2026 03:37:** `20260907_old_siglip_new_dino_ablation_r01` score **14.581879**, Δbest **-0.001192**. Near-equal aggregate, no promotion. [Запись](../experiments/ensembles/reports/20260907_old_siglip_new_dino_ablation_r01/leaderboard_result.json).

**LB07.09.2026 03:39:** `20260907_old_siglip_new_dino_stack_r01` **rejected**, score **14.209516**, Δoldstack **-0.058348**, Δbest **-0.373556**. [Запись](../experiments/ensembles/reports/20260907_old_siglip_new_dino_stack_r01/leaderboard_result.json).

## Геометрические методы дефектов — 2026-09-07

`20260907_hpr_visibility_probe_r01`: **historical/completed**, HPR feasibility на 48 SHA256-selected original-fold1/2 объектах, 512 area-weighted surface points, 6 осевых камер и radii10/100. Обработано 48/48 за 2.76s; fold0=0; synthetic contracts прошли. В выборке только 1 partial, 4 open и 0 scale positives, поэтому F1 и discrimination не заявляются. Это sampled-point visibility, а не exact triangle visibility. [Карточка](../experiments/geometry/reports/20260907_hpr_visibility_probe_r01/experiment.json), [результаты](../experiments/geometry/reports/20260907_hpr_visibility_probe_r01/results.json), [независимый аудит](../experiments/geometry/reports/20260907_hpr_visibility_probe_r01/independent_audit.json).

[Обзор topology/volume/visibility методов](../experiments/geometry/reports/20260907_defect_methods_review_r01/research_topology_volume_metric_audit.md): для `intersection` приоритетен bounded CGAL exact-predicate self-intersection probe без repair; для `open` generalized winding дополняет уже имеющиеся boundary/welded-topology признаки, но малая проба не дала основания для F1 claim; для `partial` HPR требует более крупного label-blind cache и split-isolated проверки, желательно с фактическими render cameras.
# Quality-focused fine-tuning 2026-09-07

`20260907_neargood_fold2_r01`: historical/completed; last4 blocks SigLIP, quality-only weighting, fixed epoch1/3epoch scheduler. Самостоятельная same-fold калибровка14.524775 против14.533821; позднейший matched blend показывает+.176904, CI включает0 (см.20260907_neargood_blend_comparison_r01). [Card](../experiments/siglip/reports/20260907_neargood_fold2_r01/experiment.json).

### Пререгистрация запусков после проверки исходников (2026-09-08)

- [20260908_geometry_v2_matched_head_r02](../experiments/geometry/reports/20260908_geometry_v2_matched_head_r02/experiment.json): prepared; конфигурация и исходники проверены до запуска.
- [20260908_convnext_reflection_resource_r01](../experiments/image_backbones/reports/20260908_convnext_reflection_resource_r01/experiment.json): prepared; конфигурация и исходники проверены до запуска.
- [20260908_strong_complementarity_r03](../experiments/ensembles/reports/20260908_strong_complementarity_r03/experiment.json): prepared; конфигурация и исходники проверены до запуска.
- Геометрический r01: обучение 8 моделей завершено, сериализация результатов упала; отдельный r02 восстанавливает результаты из весов без переобучения.
- Colab runtime gate: выполнен реальный Python/CUDA код на Tesla T4; загрузка данных и полное воспроизведение ещё впереди.
- [20260908_outer_nested_stack_quality_r01](../experiments/ensembles/reports/20260908_outer_nested_stack_quality_r01/experiment.json): prepared; тройное разделение development/calibration/outer-held, новые базовые головы и метамодели, отдельные quality-контроли.
- [20260908_convnext_reflection_screen_r01](../experiments/image_backbones/reports/20260908_convnext_reflection_screen_r01/experiment.json): prepared; resource-проверка пройдена на локальной RTX4070TiSUPER, 3 режима обучения ×2seed ×3TTA; ожидается20–30мин.
- [20260908_outer_nested_stack_quality_r02](../experiments/ensembles/reports/20260908_outer_nested_stack_quality_r02/experiment.json): prepared, исправлен пропущенный split_seed; прежний r01 остановился до обучения и сохранён как failed.
- [20260908_mesh_geometry_v2_all_r01](../experiments/geometry/reports/20260908_mesh_geometry_v2_all_r01/experiment.json): prepared; извлечение исправленной геометрии на всех8964+669 с переиспользованием3074 проверенных строк и повтором16.
- [20260908_stat10_raw_colab_replay_r01](../experiments/ensembles/reports/20260908_stat10_raw_colab_replay_r01/experiment.json): prepared; полное raw→features→fullrefitweights→CSV воспроизведение лучшего измеренного stat10 на ColabT4.
- [20260908_mesh_geometry_v2_all_r02](../experiments/geometry/reports/20260908_mesh_geometry_v2_all_r02/experiment.json): prepared; raw SHA проверяется по независимому исходному stat-v1, отсутствие исторических per-mesh hashes геометрического экстрактора явно отмечено.
- [20260908_convnext_reflection_continuation_r02](../experiments/image_backbones/reports/20260908_convnext_reflection_continuation_r02/experiment.json): prepared; продолжение двух недосохранённых seed43 fits, прежние4 модели не переобучаются.
- [20260908_stat10_raw_colab_replay_r02](../experiments/ensembles/reports/20260908_stat10_raw_colab_replay_r02/experiment.json): prepared; пакет Colab перенесён на Windows-диск после ENOSPC, recipe/model bytes сохраняются.

### Полученные результаты текущего исправления аудита

- Geometry-v2 recovery completed: +.471936/+.179098 к oldglobal на1021screen; дваCI пересекают0, переносвproductionнепроверен.
- Strong r03 completed: заново обучены132LR, seven-vs-three +.148939/+.154858; историческиеOOFограничениясохранены.
- Strict nested r02 completed: same-label stack13.247124 против13.095062, +.152063; всеquality-onlyальтернативы проиграли. Результаты и ограничения внесены в ANALYSIS.md.
- [20260908_siglip_spatial_adaptation_resource_r01](../experiments/siglip/reports/20260908_siglip_spatial_adaptation_resource_r01/experiment.json): prepared; ресурсный запуск общей spatial+global головы SigLIP, frozen encoder против last4LoRA.
- [20260908_stat10_colab_execution_r01](../experiments/ensembles/reports/20260908_stat10_colab_execution_r01/experiment.json): prepared; зафиксирован реальный Colabruntime Torch2.11/cu128, отличие от локального2.14 явно отражено, успех требует проверки669binaryответов.
- [20260908_siglip_spatial_adaptation_screen_r01](../experiments/siglip/reports/20260908_siglip_spatial_adaptation_screen_r01/experiment.json): prepared; SigLIP resourceпройден18.14s, frozen противlast4LoRA с общейspatial/globalголовой на2seed.
- [20260908_stat_global_area_all_r01](../experiments/geometry/reports/20260908_stat_global_area_all_r01/experiment.json): prepared; полные global-area признаки на9633, CPU2, hash-gates всехновых и переиспользуемыхмешей.
- [20260908_geometry_v2_oof_refit_r01](../experiments/ensembles/reports/20260908_geometry_v2_oof_refit_r01/experiment.json): prepared; zero/geom2 heads, три исходных OOF-фолда, дваseed, все scalers толькоfit, полныйrefitотключён дооценки.

- [20260908_global_area_geom2_oof_refit_r01](../experiments/ensembles/reports/20260908_global_area_geom2_oof_refit_r01/experiment.json): prepared; протокол, контроль и SHA исходников зафиксированы до запуска 2026-09-08T00:09:18.019451+00:00.

- [20260908_geometry_production_fold0_transfer_r01](../experiments/ensembles/reports/20260908_geometry_production_fold0_transfer_r01/experiment.json): prepared; протокол, контроль и SHA исходников зафиксированы до запуска 2026-09-08T00:09:18.019451+00:00.

- [20260908_geometry_global_full_refit_r01](../experiments/ensembles/reports/20260908_geometry_global_full_refit_r01/experiment.json): prepared 2026-09-08T00:15:52.928454+00:00; фиксированный full8964 refit после слабого положительного quality-сигнала, без promotion; defects baseline сохраняются.

- [20260908_global_geometry_production_fold0_transfer_r01](../experiments/ensembles/reports/20260908_global_geometry_production_fold0_transfer_r01/experiment.json): prepared 2026-09-08T00:16:31.086443+00:00; исходники и контрольные входы проверены до исполнения.

- [20260908_stat10_colab_execution_r02](../experiments/ensembles/reports/20260908_stat10_colab_execution_r02/experiment.json): prepared 2026-09-08T00:16:31.086443+00:00; исходники и контрольные входы проверены до исполнения.

- [20260908_geometry_quality_candidates_submission_r01](../experiments/ensembles/reports/20260908_geometry_quality_candidates_submission_r01/experiment.json): prepared 2026-09-08T00:24:30.246627+00:00; два fixed10% quality-only кандидата после full8964refit; десять дефектов exactbest; локальный прирост слабый, без promotion.

- [20260908_stat10_colab_execution_r03](../experiments/ensembles/reports/20260908_stat10_colab_execution_r03/experiment.json): prepared 2026-09-08T00:26:47.959024+00:00; перенос завершённых mesh-признаков с зафиксированной цепочкой SHA в новую VM, ожидается доступная GPU. Не исполнялся.

- [20260908_stat10_local_raw_recovery_r01](../experiments/ensembles/reports/20260908_stat10_local_raw_recovery_r01/experiment.json): prepared 2026-09-08T00:27:51.730804+00:00; correctedrawreplay локально на4070, всеweights/rawSHAпроверяются; не заменяет ColabCSVgate.

### Продолжение незавершённого Colab replay

В r03 исправлена ссылка на старый r02 launcher, добавлены отдельная установка зависимостей и запуск с явными аргументами. Проверены три контракта: строгий успех только при boolTrue + integer0, команда именно r03, отсутствие наследованных notebook argv. Архивы/source/config сохраняют прежние SHA. [Команды и подготовка](../experiments/ensembles/reports/20260908_stat10_colab_execution_r03/REMOTE_LAUNCH.md), [фактические попытки GPU](../experiments/ensembles/reports/20260908_stat10_colab_execution_r03/allocation_attempts_resume.json). Новый remote inference не состоялся; оценки и сабмиты не менялись.

[Дополнительная сверка незавершённых пунктов](../experiments/baseline_and_other/reports/20260908_shared_audit_review_r01/REMAINING_GAPS.md): точный nested-повтор семи исторических producers — отдельное исследование минимум84fits, включая60GPU. Его отсутствие явно отражено; имеющийся результат3-source nested не выдаётся за этот повтор.

- [20260908_stat10_local_pinned_recovery_r02](../experiments/ensembles/reports/20260908_stat10_local_pinned_recovery_r02/experiment.json): prepared 2026-09-08T08:05:49.253079+00:00; отдельный локальный CUDA runtime с точными Colab-зависимостями. Неизменённый r03 проверит669ответов; это переносимость, без нового обучения или оценки.

- [20260908_stat10_local_pinned_recovery_r03](../experiments/ensembles/reports/20260908_stat10_local_pinned_recovery_r03/experiment.json): prepared 2026-09-08T08:14:20.304887+00:00; повтор послеAF_UNIX path too long в r02. CUDA/pins прошли, теперь TMPDIR=/tmp/s10r03; socket bind проверен, source/модели неизменны.

- [20260908_stat10_local_pinned_recovery_r03](../experiments/ensembles/reports/20260908_stat10_local_pinned_recovery_r03/experiment.json): completed;75.204841с,669объектов,0changedcells, exactsubmissionSHA. r02failure сохранён, shortIPCисправление проверено.

- [20260908_nested_seven_producers_r01](../experiments/ensembles/reports/20260908_nested_seven_producers_r01/experiment.json): prepared 2026-09-08T09:18:39.673851+00:00; строгая проверка семи источников с переобучением всех supervised-компонент внутри внешних фолдов. План84обучения (60GPU+24CPU); рецепты и код готовятся, обучение ещё не запускалось.

- 20260908_nested_seven_producers_r01: конфигурация и84job-файла зафиксированы 2026-09-08T09:35:20.453391+00:00. Проверяются семейства старых моделей с явно закреплёнными новыми рецептами; прежний supervised-выбор признаков исключён. Перед полнойGPUочередью5training-onlyпроб; первые2CPUjob — полноценные компоненты.

- [20260908_nested_seven_producers_r02](../experiments/ensembles/reports/20260908_nested_seven_producers_r02/experiment.json): prepared 2026-09-08T09:46:15.896178+00:00; продолжение строгого nested-протокола. Две CPU-компоненты r01 переиспользуются после точного независимого replay; осталось82обучения. Эффективныйbatch8 сохранён, microbatch увеличен для проверки скорости; held-метрики не вычислялись.

- 20260908_nested_seven_producers_r02: active 2026-09-08T09:57:38.013570+00:00; независимый prefit-аудит84jobs/48inputpins PASS,5GPUпроб PASS с пиком7.553GiB. Реальный SigLIP fullfit идёт,6/24CPU producers готовы. Оценка13.31GPUчаса предварительная, без накладных расходов; held-метрики ещё не вычислялись.

- 20260908_nested_seven_producers_r02, проверка 2026-09-08T10:07:49.462035+00:00: первый GPUfit SigLIP выполнен за936.4754с,996обновлений/0пропусков. Независимый replay16объектов точно совпал (maxabs0). Автоматически начат DINO; CPU8/24 завершены. [Первичный replay](../experiments/ensembles/reports/20260908_nested_seven_producers_r02/independent_audits/o0_i0_siglip_current/replay.json); метрики качества пока нет.

- [20260908_repository_score_review_r01](../experiments/baseline_and_other/reports/20260908_repository_score_review_r01/experiment.json): active 2026-09-08T10:38:32.376502+00:00; ревью оставшихся ошибок метрики, split/preprocessing, neuraltrain/inference и экспорта. Новых fit/score нет.

- [20260908_repository_score_review_r01](../experiments/baseline_and_other/reports/20260908_repository_score_review_r01/REVIEW.md): completed 2026-09-08T10:58:29.940620+00:00;8 основных находок. Реальный ConvreplayAPI-сбой исправлен отдельной версией, GPUreplaymaxabs0, обучение продолжено. Остались input/schema, accumulation, legacyTF32, AP-labeling и packaging. ФормулаF1/текущийnestedlabelpath без новых найденныхошибок; нового score нет.

- 20260908_nested_seven_producers_r02: CPU24/24 complete; GPU3/60 complete. После сохранённого сбоя replayer продолжениеorchestration_r03 прошло независимый аудит; реальныйConvcheckpointreplaymaxabs0, начатConvNeXt-small. Trainingconfig и84jobs неизменны.

- [20260908_repository_score_fixes_r01](../experiments/baseline_and_other/reports/20260908_repository_score_fixes_r01/experiment.json): active 2026-09-08T11:31:09.779437+00:00; исправления замечаний review, проверки CPU и saved-output parity. Версии новых training runners сохраняют pinned текущего nested-прогона; новых fit/score нет.

- [20260908_repository_score_fixes_r01](../experiments/baseline_and_other/reports/20260908_repository_score_fixes_r01/FIXES.md): completed 2026-09-08T11:46:35.685777+00:00;61 CPU tests PASS, real CatBoost669 probability/CSV exact, canonical9PT+33CBM package checked. Fixed-final-epoch v2 runners + sample-weighted accumulation, explicit precision/TTA, strict inputs and separate quality AP. Active r02 retains53 unchanged pins; CPU24/24,GPU7/60; additive AP job waits for full evaluation. No new score.

- [20260909_stack7_full_refit_r01](../experiments/ensembles/reports/20260909_stack7_full_refit_r01/experiment.json): prepared 2026-09-09T15:30:43.445838+00:00; user-authorized full8964 refit of validatedstack7 and669-row submission. CPU/GPU/meta separateimmutablelaneconfigs; no newfit yet, calibrationtransfer notnewindependentscore.

- 20260909_stack7_full_refit_r01: active 2026-09-09T15:40:52.844225+00:00; оба CatBoost-источника обучаются на всех8964 строках, последовательная очередь5GPU запущена. Отдельно строится метамодель на8964 held-OOF; экспорт разрешён только после replay всех669 объектов каждого источника. Нового score пока нет.

- 20260909_stack7_full_refit_r01, 2026-09-09T15:46:54.449663+00:00: CPU2/2 и метамодель готовы, оба CPU replay669 exact. GPU5 в очереди; первый SigLIP активен.18 CPU-проверок PASS. Финализатор и фоновая проверка запущены; CSV ещё не создан.

- [20260909_stack7_full_refit_r01](../experiments/ensembles/reports/20260909_stack7_full_refit_r01/experiment.json): completed 2026-09-09T18:45:06.531829+00:00; все 7 источников обучены на 8 964 объектах. Все 7 replay на 669 test-объектах exact, итоговый meta/CSV replay exact. [Submission](../experiments/ensembles/reports/20260909_stack7_full_refit_r01/submission.csv), SHA `b158856d…a33dab3`. Новый local/LB score не измерялся; готов к загрузке.

- 20260909_stack7_full_refit_r01, LB от пользователя: **14.59367**, новый лучший результат; **+0.010599** к прежнему14.58307118. CSV SHA `b158856d…a33dab3` подтверждён. [Первичная запись LB](../experiments/ensembles/reports/20260909_stack7_full_refit_r01/leaderboard_result.json). Прирост небольшой; вклад quality и дефектов по одному итоговому баллу не определяется.

- [20260909_post_refit_data_analysis_r01](../experiments/baseline_and_other/reports/20260909_post_refit_data_analysis_r01/experiment.json): prepared 2026-09-09T20:21:56.337094+00:00; анализ потерь quality/дефектов, связи ошибок с геометрией и визуальными соседями, фактического покрытия ракурсов. До3 быстрых quality-expert screens с изоляцией dev/cal/held. Постфактум исследование; новых результатов пока нет.

- [20260909_post_refit_data_analysis_r01](../experiments/baseline_and_other/reports/20260909_post_refit_data_analysis_r01/experiment.json): completed 2026-09-09T20:47:04.414658+00:00; four analysis lanes and nine CPU fits complete. Quality raw87 heads all negative; hard-OR −0.371208,268 shared singleton misses. [Results and data-driven next checks](../experiments/baseline_and_other/reports/20260909_post_refit_data_analysis_r01/REPORT.md). No new submission.

- [20260909_geometry_signal_validation_r01](../experiments/geometry/reports/20260909_geometry_signal_validation_r01/experiment.json): prepared 2026-09-09T20:50:57.383882+00:00; parallel geometry permutation, close-copy topology and localized-map resource gates after stack7 data analysis. No new score or GPU fit yet.

- [20260909_localized_edges_screen_render_r01](../experiments/geometry/reports/20260909_localized_edges_screen_render_r01/experiment.json): prepared 2026-09-09T20:58:05.513107+00:00; localized-edge render3074 after resource16PASS; fourCPUworkers, no model score.

- [20260910_localized_edge_dino_resource_r01](../experiments/image_backbones/reports/20260910_localized_edge_dino_resource_r01/experiment.json): prepared 2026-09-09T21:07:43.142102+00:00; pairedDINO resource16 after CPUrender gate;23%GPUmemorycap,no supervisedscore.

- [20260910_localized_edge_dino_resource_r01](../experiments/image_backbones/reports/20260910_localized_edge_dino_resource_r01/experiment.json): completed 2026-09-09T21:12:59.199882+00:00;16pairedDINOfeatures in12.30s,1.36GBpeak,no classifier score.

- [20260910_localized_edge_dino_screen_r01](../experiments/dino/reports/20260910_localized_edge_dino_screen_r01/experiment.json): prepared 2026-09-09T21:12:59.199882+00:00; streaming3074pairedfeatureextraction then matched4CPUheadfits, seeds42/43,200updates perhead, freshbotharmsnormal descriptors. No newscore yet.

- Итоги10.09: geometry signal validation completed; localized render3074 completed; DINO paired4fits rejected, tail-moment paired4fits rejected. Первичные ссылки и значения — в разделе10.09 в начале документа.

- [20260910_stat_canonical_screen_r01](../experiments/geometry/reports/20260910_stat_canonical_screen_r01/experiment.json): prepared 2026-09-09T21:42:39.708833+00:00; matched canonical-vs-raw-v2 geometry screen, coverage/history audits parallel. No new score yet.

- [20260910_component_relations_resource_r01](../experiments/geometry/reports/20260910_component_relations_resource_r01/experiment.json): historical/completed; resource16 in4.42s, weldingreducescomponents6/16, top8overflowupto60%area. No model score; overflow visualgroup needed.

- [20260910_component_relations_resource_r02](../experiments/geometry/reports/20260910_component_relations_resource_r02/experiment.json): resource CPU render16 whole/top8/real-overflow groups registered; no embeddings or classifier.

- [20260910_dino_dense_depth_resource_r01](../experiments/dino/reports/20260910_dino_dense_depth_resource_r01/experiment.json): prepared GPU resource16 dense-last4vsall12 feasibility, no validation score.

- [20260910_full_triangle_resource_r01](../experiments/geometry/reports/20260910_full_triangle_resource_r01/experiment.json): prepared full-face127trianglefeature resource16; separatefromsampling357localpoints, no classifier score.

- [20260910_full_triangle_screen_r01](../experiments/geometry/reports/20260910_full_triangle_screen_r01/experiment.json): prepared full3074×127 afterresource16PASS; full-face distributions, no classifier score.

- [20260910_seven_source_error_overlap_r01](../experiments/baseline_and_other/reports/20260910_seven_source_error_overlap_r01/experiment.json): зарегистрирован анализ общих и разных ошибок семи nested-источников; без обучения моделей и новых сабмитов.

- [head_candidate_r01: full-face candidate](../experiments/geometry/reports/20260910_full_triangle_screen_r01/head_candidate_r01/experiment.json): два CatBoost с двумя сохранёнными контролями на каждом seed, зарегистрировано до обучения.

- [20260910_component_relations_own_sphere_resource_r03](../experiments/geometry/reports/20260910_component_relations_own_sphere_resource_r03/experiment.json): индивидуальная нормализация компонент на тех же16мешах; исходные координаты/масштаб сохранены какметаданные. Зарегистрировано до расчёта, безlabels/GPU/encoder.

## Компонентный визуальный эксперт: подготовка 10.09

- [CPU full3074 cache](../experiments/geometry/reports/20260910_component_own_sphere_screen_r01/experiment.json): зарегистрировано; сначала resource на двух крупнейших мешах (7.72M/5.83M граней), явные состояния недоступной геометрии, неожиданные ошибки останавливают расчёт.
- [GPU resource16](../experiments/dino/reports/20260910_component_embedding_resource_r01/experiment.json): зарегистрировано; группа против целого native-gray объекта при одинаковых масках, metadata и RGB-global tokens. Только после завершения текущего DINO; обучение головы ещё не выполнялось.

- 20260910_dino_dense_depth_screen_r01: completed, independent audit PASS. Seed42 last4 **13.004630** → all12 **12.900769**; seed43 **12.961685** → **12.766534**. Defect contribution **+0.158689/+0.141420**, quality **−0.262549/−0.336571**. All4×585updates without skip; actual saved-model replay1521 exact. Retain all12 as a defect expert for frozen extended testing; no whole-model promotion. [Report](../experiments/dino/reports/20260910_dino_dense_depth_screen_r01/REPORT.md).

- 20260910_component_embedding_resource_r01: completed resource16,29.973s,0.416GiB allocated CUDA. Original RGB cache reproduced exactly on96views; nativewhole repeat exact.89groups/88visible; no classifier metric.

- 20260910_component_own_sphere_screen_r01: largest2 resource workers succeeded; aggregation failed on success-record failure:null. Versioned recovery verified existing artifacts without rerender. Full3074 r02 prepared and centrally pinned: config `0bd21f1d…a118d`, runner `60fbf986…6af`; original failure evidence retained.

- [20260910_component_embedding_screen_r01](../experiments/dino/reports/20260910_component_embedding_screen_r01/experiment.json): prepared. Frozen matched DINO descriptors for3074 objects; own-component versus whole-view control shares organizerRGB and all relation/visibility inputs. First16 must reproduce resource exactly. No classifier fit or score; waits for completed CPU renders and free GPU.

- [20260910_dino_dense_depth_transition_analysis_r01](../experiments/dino/reports/20260910_dino_dense_depth_transition_analysis_r01/experiment.json): prepared fixed CPU diagnostic of quality and defect FP/FN transitions, no fit/threshold tuning. Hashes and1021screen identities pinned before evaluation.

- [20260910_dino_dense_depth_extended_r01](../experiments/dino/reports/20260910_dino_dense_depth_extended_r01/experiment.json): prepared frozen evaluation5890 IDs outside these models train/cal/screen3074. Four fixed models and cal recipes; predeclared all12, all10-defect splice, partial+scale splice versuslast4 perseed. Final baselinequality preserved exactly in defect-only variants. All predictions saved before opening labels; these labels have project history, so this is not pristine validation.

- [20260910_component_context_screen_r01](../experiments/dino/reports/20260910_component_context_screen_r01/experiment.json): prepared matched single jointheads, four40epochCPUfits (2seeds×whole/part). Same globalRGB/geometry/relations/masks, componentvisualcontent only changes. First16resource threeupdates, no score; fullfit waits3074encoder.

- 20260910_dino_dense_depth_transition_analysis_r01: completedr02. Quality errors fall by4 eachseed, yet good F1 loses because TP→FN18/22 exceeds FN→TP2/3. No refit or recalibration. [Transitions](../experiments/dino/reports/20260910_dino_dense_depth_transition_analysis_r01/REPORT.md).

- 20260910_component_context_screen_r01: CPUresource16 passed2×3updates and savedmodelreplayexact,2.285s. Fullfit remains prepared pending3074 descriptors.

- [20260910_component_own_sphere_associations_r01](../experiments/geometry/reports/20260910_component_own_sphere_associations_r01/experiment.json): prepared fixed descriptive component/visibility associations with labels and actual stack7 outer-held FP/FN. No classifier or scoreclaim; finalrendercompletionhash waits thenconfigrevision pinned beforeanalysis.

- Component encoder/context heads: queued registered pipeline after fullrender completion and extendedDINO process exit. Source/config hashes rechecked before each stage; failure stops downstream work. [Pipeline recipe](../experiments/dino/reports/20260910_component_context_screen_r01/pipeline_config.json).

- 20260910_dino_dense_depth_extended_r01: completed5890, all4known16rawreplaysmaxabs0/binariesexact; predictionsfrozenbeforelabels. Wholeall12 Δ−0.104826/−0.228020; all10defect-only Δ**+0.061982/+0.059774**, finalqualityexact; partial+scale Δ−0.006798/−0.001922. No recalibration, newsubset selection, or productionpromotion.

- Extended5890 independent completion audit PASS: exact all8scores/AP/F1, checkpointseed/depth/train1553, calhashes and finalqualityisolation. All10defect CI95 seed42[+.006032,+.117732], seed43[−.004279,+.123313]; conditional on fixedmodels/recipes and reused label history. [Audit](../experiments/dino/reports/20260910_dino_dense_depth_extended_r01/independent_audit/REPORT.md).

- [20260910_component_transform_prefetch_resource_r01](../experiments/dino/reports/20260910_component_transform_prefetch_resource_r01/experiment.json): prepared resource16 AB/BA comparison of ordered CPU transform prefetch; samepergroupGPUbatch boundaries/precision and exactdescriptorvalue/dtype parity. No labels/score. Existingqueuedencoder unchanged.

- [20260910_dino_good_training_coverage_r01](../experiments/dino/reports/20260910_dino_good_training_coverage_r01/experiment.json): prepared fixed descriptive true-good transition cohorts; actualtrain1553-only DINO/SigLIP neighbors and13predeclaredgeometry columns. No model/threshold tuning or scoreclaim.

- [20260910_component_embedding_streaming_r01](../experiments/dino/reports/20260910_component_embedding_streaming_r01/experiment.json): prepared, source/config/input pins verified; independent streaming/controller preflight PASS. Same descriptors and fixed head recipe, overlaps encoder with liveCPU rendering.

- [20260910_component_context_streaming_pipeline_r01](../experiments/dino/reports/20260910_component_context_streaming_pipeline_r01/experiment.json): prepared, source/config/input pins verified; independent streaming/controller preflight PASS. Same descriptors and fixed head recipe, overlaps encoder with liveCPU rendering.

- [20260910_component_embedding_streaming_r02](../experiments/dino/reports/20260910_component_embedding_streaming_r02/experiment.json): prepared, all config/source/input pins checked before execution. Actual16item GPU smoke required before full streaming; preserves failedr01 evidence.

- [20260910_dino_quality_component_diagnostic_r01](../experiments/dino/reports/20260910_dino_quality_component_diagnostic_r01/experiment.json): prepared, all config/source/input pins checked before execution. Fixed16 algebraic substitutions of rawquality/rawdefects/consistency/qualitythreshold; no refits, tuning or candidate scores.

- 20260910_dino_good_training_coverage_r01: completed, independent audit PASS. Reference1553/234good; lostboth30/lostunion178/retainedboth452. Combined median goodtop10 fraction .25/.30/.50. Descriptive coverage association, no model gain. [Report](../experiments/dino/reports/20260910_dino_good_training_coverage_r01/REPORT.md).

- [20260910_component_context_streaming_r02](../experiments/dino/reports/20260910_component_context_streaming_r02/experiment.json): prepared, actual r02 resource16 complete and independently audited; same classifier recipe, versioned output/model paths and input pointers. Full3074 streaming and terminal producer gates pinned.

- [20260910_dino_quality_wholecohort_diagnostic_r01](../experiments/dino/reports/20260910_dino_quality_wholecohort_diagnostic_r01/experiment.json): prepared fixed all16 substitutions, whole5890 confusion counts/precision/recall, no score/ranking/selection. Parent artifacts immutable.

- 20260910_component_transform_prefetch_resource_r01: completed; all descriptor values exact; resource16 AB/BA mean runtime8.1582→5.7604s. [Report](../experiments/dino/reports/20260910_component_transform_prefetch_resource_r01/REPORT.md).

- 20260910_dino_quality_component_diagnostic_r01: completed; all16 quality factorial endpoints replay exact, no tuning/candidate selection. [Report](../experiments/dino/reports/20260910_dino_quality_component_diagnostic_r01/REPORT.md).

- 20260910_dino_quality_wholecohort_diagnostic_r01: completed; all16 quality factorial endpoints replay exact, no tuning/candidate selection. [Report](../experiments/dino/reports/20260910_dino_quality_wholecohort_diagnostic_r01/REPORT.md).

- Current component execution: failed streamingr01 and mistaken waiting-controller invocation preserved; r02 actual16-item GPU smoke independently passed. Reviewed streaming controller now runs encoder while CPU producer continues; same fixed head starts only after full terminal manifests. Runtime snapshot: experiments/dino/reports/20260910_component_context_streaming_r02/CURRENT_RUNTIME_SNAPSHOT.json.

- [20260910_component_own_sphere_associations_r02](../experiments/geometry/reports/20260910_component_own_sphere_associations_r02/experiment.json): prepared; static pins verified. Terminal producer/association hash remains unset and full execution waits exact completion.

- [20260910_component_scalar_incremental_r01](../experiments/geometry/reports/20260910_component_scalar_incremental_r01/experiment.json): prepared; static pins verified. Terminal producer/association hash remains unset and full execution waits exact completion.

- 20260910_component_own_sphere_associations_r02: final config pinned `f242658b20bcf1c7fc82981f9e9fe54fcecbaaf5861673ce6c20d00ceeb2858f` after completed3074 producer `5e7c609c56518b69d8a144294de0caa1c7459421dbc74639f2f36f6d1fcd2f0d`; descriptive analysis ready, no classifier fit.

- Component full3074 render completed in4688.16s and frozen streaming descriptors completed in1360.80s, no score. Head stopped before fit on resource item-path pin mismatch; versioned config recovery in preparation.

- [20260910_quality_weighted_expert_r01](../experiments/dino/reports/20260910_quality_weighted_expert_r01/experiment.json): prepared and exact static pins verified; config `3db76980e6c02349a0609d29b1ac58f7ef9b6e3f942023a544bdf4ff21c7d1b1`. Three quality weighting arms × two seeds, same frozen-view head, cal500-only threshold; no measured gain yet.

- [20260910_component_context_streaming_r03](../experiments/dino/reports/20260910_component_context_streaming_r02/HEAD_RECOVERY_R03.json): prepared and exact static pins verified; config `9225670d3d5e50b33765055d53bd0eb2db66364d799b40c57b5e9d4c7d92478e`. Head recovery after path failure; same fixed four-fit recipe and completed3074 descriptors; no encoder rerun.

- 20260910_component_scalar_incremental_r01: r02 final config `6f9580fa767e43f24255caf79e5feabb62d0ba3e8887b08238175621fa85cee8` registered; fixed10 component summaries appended to exact raw-v2 controls, two seeds, no subset selection.

- 20260910_quality_weighted_expert_r01: six CPU fits completed14.21s; independent audit preregistered config `faf1a2fec77d95d1e5d7843e13be1866b5072bac976b4aa7dc4ebf3ee235d4a4`, verifier `4fcafaeb6e0534d93b7e4f0c74b630270f9bcaad76f1d666c41feadc31b159ac`. No weighting variant promoted.

- Component associations r02 completed3074: quality FN73/TP398, preserved-group medians4/2; all10 features and11labels retained, descriptive only. [Report](../experiments/geometry/reports/20260910_component_own_sphere_associations_r02/REPORT.md).

- Dedicated adversarial role added per user; four decision objections accepted, no MLfit or score. [Review](../experiments/baseline_and_other/reports/20260910_adversarial_decision_review_r01/REPORT.md).

- Component head four fits completed104.65s. Independent audit v1 preserved numerical replay failure caused by different batch boundaries; v2 verifier `ed4cab10de708d715213bc8d5802d9d89e2dfcf9a0a9bcb8c7ecce95eaf99b8c` registered with original eval batching, no model or predictions changed.

- 20260910_quality_weighted_expert_extended_r01: r02 registered `5a022e4404e38c716cd610f957a64f05c025f105b24455e8324ee2c2567021ab`; fixed all6 models, unchanged thresholds, exact known64 batching, frozen5890 raw before label evaluation; no new fit.

- Component scalar metric audit verifier registered `6549fd75ffd4110c0cc2bc51d14e37619f335cdf47f570efa81ab65cb087b80e`; completed two-fit artifacts unchanged.

- Quality weighting6fits completed/auditPASS: x2 quality-score Δ−0.159011/−0.081407, rare Δ+0.013111/−0.292791 versus same uniform. Uniform externalDINO-only quality Δ+0.414201/+0.360713; frozen5890 evaluation registered, no production promotion.

- Component scalar2fits completed/auditPASS: full Δ−0.186705/−0.021553, defect-only +0.045755/−0.065159. Rejected current recipe.

- DenseDINO5461 remains prepared, no GPU launch; adversarial priority review recorded.

- Component visual head r03 completed/auditv2PASS:12.620729→12.767018 and12.314855→12.663415, Δ+.146289/+.348559; both conditionalCI include0. Retain for incremental control, no production/LB claim. [Report](../experiments/dino/reports/20260910_component_context_streaming_r02/full_r03/REPORT.md).

- Frozen quality5890 completed/auditPASS: uniform externalDINO Δ+.116178/+.226148, conditionalCI[-.075668,.303940]/[.023149,.438036]. Weights vsuniform: x2−.222757/−.027620, rare−.030722/+.064613. Retain separateuniformexpert, no weighted or production promotion. [Report](../experiments/dino/reports/20260910_quality_weighted_expert_extended_r01/REPORT.md).

- [20260910_quality_expert_stack7_fixed_r01](../experiments/ensembles/reports/20260910_quality_expert_stack7_fixed_r01/experiment.json): prepared; exact source/input pins checked, config `cee3a639b8e13047c1fa444dd30c2afaee90fc043cab491f96672aa511db0aa9`. No new score yet.

- [20260910_component_zero_visual_control_r01](../experiments/dino/reports/20260910_component_zero_visual_control_r01/experiment.json): prepared; exact source/input pins checked, config `b79072cc886111f2dbd48d1fafd24471a3d8c02bd678ced3f91e99d3814bed47`. No new score yet.

- [20260910_quality_outer_split_expert_r01](../experiments/dino/reports/20260910_quality_outer_split_expert_r01/experiment.json): prepared; all static pins verified, config `36938fda8c8b79a08c1bac0d24f2fcdc80bf7ede89910f349122254cc8f8100d`. Six uniform quality fits on original three outer dev/cal/held splits × seeds42/43. Same stack7 defect binaries, per-dev scalers, all-six raw before calibration, no new score yet.

- Fixed5890 quality experts versus stack7 completed/auditPASS: all six direct replacements negative; uniform Δ−0.338568/−0.344950 with CI below0. Rejected. [Report](../experiments/ensembles/reports/20260910_quality_expert_stack7_fixed_r01/REPORT.md).

- Component zero visual two fits completed48.19s/auditPASS: zero12.401060/12.202698; whole12.620729/12.314855; part12.767018/12.663415. Part−zero +.365958/+.460717, CI includes0 bothseeds. [Report](../experiments/dino/reports/20260910_component_zero_visual_control_r01/REPORT.md).

- Outer uniform quality six fits completed37.77s: score13.913035/13.885164 versus matched stack7 14.252818, Δ−.339783/−.367654. All ten defect bits exact; rejected direct replacement, completion audit pending. [Report](../experiments/dino/reports/20260910_quality_outer_split_expert_r01/REPORT.md).

- [20260910_component_semantic_global_r01](../experiments/dino/reports/20260910_component_semantic_global_r01/experiment.json): prepared; all static pins verified, config `bd09a572835b5a2a0d78bea8dd6c570b34af394b4220da576251aca643602eeb`. Fixed joint11-output semantic globals + component zero/whole/part six-fit ablation; same architecture and 40 epochs, all6 raw before cal, no new score yet.

- Component semantic global r01 stopped before any fit at scaler training-ID hash contract. Source/config/log preserved; equivalent ID serialization fix in preparation, no score.

- [20260910_component_semantic_global_r02](../experiments/dino/reports/20260910_component_semantic_global_r01/RECOVERY_R02.json): recovery prepared; all static pins verified, config `363e49e7efaebdbaea16da4d70a2e681337a95d6af799ec6baf87f6402cff7b3`. Correct canonical serialization of unchanged training IDs; same six-fit recipe, fresh outputs/models; r01 failure retained.

- Outer quality completion audit v3 PASS: all six cal/held raw arrays exact under original CPU4/B64; dev-only scalers and all binary/metric replay exact. Conditional CI deltas [−.493952,−.179814]/[−.531739,−.206315]. Auditor v1 dtype failure and v2 thread/tolerance issue preserved; producer unchanged. [Audit](../experiments/dino/reports/20260910_quality_outer_split_expert_r01/independent_audit_v3/REPORT.md).

- Component semantic global r02 completed six fits146.69s: zero12.990041/13.005710, whole13.427906/13.304133, part13.046932/13.042166. Part−whole −.380974/−.261967, part−zero +.056891/+.036455. Reject this recipe for promotion, preserve prior DINO-only part positives; audit pending. [Report](../experiments/dino/reports/20260910_component_semantic_global_r01/REPORT.md).

- Semantic component r02 independent audit PASS: all6 raw replays exact; independent NumPy score agrees to1.78e-15. Part−whole conditional CI [−.807665,+.052678]/[−.637531,+.103667], no demonstrated gain. No promotion/refit/submission. [Audit](../experiments/dino/reports/20260910_component_semantic_global_r01/independent_audit_r02/REPORT.md).

- DINO5461 resource r02 pins revalidated after completion of cheap quality/component controls. Two optimizer steps per depth on16 training IDs; no held metric or full launch yet.

- DINO5461 resource16 PASS, four successful optimizer updates, peak1.10/1.98GB, no score. Full four-fit source/config pins reverified; primary endpoint SINGLE full11, fixed defect splice secondary. Launch registered after adversarial review.

- DINO5461 full run active on local GPU, PID1210858: first depth4/seed42 complete2049 updates,0 skipped, exact raw reload; remaining arms running. No metric yet; live snapshot and primary single11 endpoint in [card](../experiments/dino/reports/20260910_dino_dense_depth_large_r01/experiment.json).

- PointNeXt isolated native runtime CPU PASS: strict96 keys,4,528,808 parameters, tiny FPS/radius/scatter checks. No full forward/GPU or classifier score. [Report](../experiments/dino/reports/20260910_pointnext_native_runtime_r01/REPORT.md).

- Bounded review-only inventories registered: [augmentation coverage](../experiments/baseline_and_other/reports/20260910_augmentation_coverage_review_r01/REVIEW.md), [cached3D source/license review](../experiments/baseline_and_other/reports/20260910_new_3d_signal_research_r01/RESEARCH.md), [independent next-priority criticism](../experiments/baseline_and_other/reports/20260910_next_signal_adversarial_r01/REVIEW.md). Historical scores retain their original protocols; no new measurements.

- PointNeXt nativeGPU resource16 completed56.48s: exact repeats, batch max9.54e-6, final64×1024local +1024global, peak0.1544GiB. Critic fixes applied before execution; no classifier or score. [Results](../experiments/dino/reports/20260910_pointnext_native_gpu_resource_r01/REPORT.md).

- PointNeXt local3074 extraction active, PID1215709; first16 all fields/dtypes exact to resource. Batch1 FP32, external cache, no labels/fits/score. [Card](../experiments/dino/reports/20260910_pointnext_native_local3074_r01/experiment.json).

- PointNeXt native3074 cache completed701.943s, known16exact, independent all3074CPUartifact audit PASS; no classifier score. [Completion](../experiments/dino/reports/20260910_pointnext_native_local3074_r01/REPORT.md).

- PointNeXt local head fixed6CPUfits launched after source corrections, five tests and cache audit. Zero/mean/local×2seeds40epochs; common512→11, primarylocal−mean/local−zero, all6raw beforecal. [Card](../experiments/dino/reports/20260910_pointnext_local_head_r01/experiment.json).

- PointNeXt local head six fits completed217.413s; zero13.258241/13.246770, mean13.489784/13.552035, local13.806950/13.551656. Source gains positiveboth; local−mean+.317166/−.000379 inconclusive. Independent all6CPUreplays exact. Preserveall6 for frozen5890extension, no promotion/refit/submission. [Report](../experiments/dino/reports/20260910_pointnext_local_head_r01/REPORT.md).

- Point sampling extension resource16 completed5.285s/664.78MiB, historical known16 bytes exact. Full5890 CPU sampling launch registered, immutable sampler and per-mesh hashes; no labels/fits. [Card](../experiments/dino/reports/20260910_pointnext_extended_points_r01/experiment.json).

- Point sampling full5890 completed451.656s/2493.30MiBRSS; CPU artifact audit PASS, new16 exact to resource. Native5890GPU launch registered after critic fresh-report/noclobber fixes and DINO audit release. [Card](../experiments/dino/reports/20260910_pointnext_native_extended5890_r01/experiment.json).

- DINO5461 all4fits completed3322.407s, independent all4GPU3503-row raw replays exact/auditPASS. Last4→all12:13.267478→13.502640,13.368229→13.284426; full11 +.235162/−.083802 mixed. Fixeddefect10splice +.109019/+.060852 preserved as secondary two-model contribution; no promotion/refit/submission. [Report](../experiments/dino/reports/20260910_dino_dense_depth_large_r01/REPORT.md).

- Same3003held DINO scaling analysis/rootverification PASS: large−old last4+.441373/+.679411, all12+.939105/+.769329; samecal500, oldtrain subset5461, no recalibration. Combined larger train/updates/preprocessing benefit, not data-only or new LB. [Report](../experiments/dino/reports/20260910_dino_dense_depth_large_r01/data_scaling_analysis/REPORT.md).

- Proper SupCon design review + train-only pair analysis completed:80exactprofiles/40singletons on1553; rare scale/intersection anchors~97%/~86% lack other same-profile objects. One matchedtwo-forwardBCE vs+.1SupCon CPUcontrast prepared, no score. [Review](../experiments/baseline_and_other/reports/20260910_supcon_design_review_r01/RESEARCH.md).

- NativePointNeXt5890 completed1157.571s, CPUartifact auditPASS. All6 frozenhead inference + independent CPU5890 replays exact, metricsauditPASS. Source transfer FAILED: local-zero−.050610/−.264758; mean-zero−.287538/−.273680. Rejectcurrentrecipe escalation, preserve originalpositive1021. [Report](../experiments/dino/reports/20260910_pointnext_frozen_extended5890_r01/REPORT.md).

- [SupCon четыре обучения](../experiments/dino/reports/20260910_profile_supcon_head_r01/experiment.json): completed133.778s; matchedtwo-forwardBCE→SupCon **13.221843→13.364923 /13.426614→13.335630**. Общая дельта смешанная, вкладдефектов +.089577/+.088546. Независимый аудит фактически PASS: все4×1521 raw/recipes/binaries точны; оба общих CI через0. Seed-метаданные разъяснены отдельным CORRECTION.

- [SupCon frozen5890](../experiments/dino/reports/20260910_profile_supcon_frozen5890_r01/experiment.json): completed; independentauditPASS все4known64+5890 точны. Общаядельта +.092006/−.006033; дефекты +.021191/+.027451, все95%CI через0. Положительное наблюдение сохранено, exactSupCon больше не масштабируем; BCEquality/SupCondefects — только двухмодельное разложение.

- [DINO large: профили ошибок](../experiments/baseline_and_other/reports/20260910_dino_large_error_profiles_r01/experiment.json): CPU-анализ зарегистрирован; все4 старые/новые пары на одинаковых3003 held, частоты FP по истинным профилям и переходы good FN, без нового обучения.

- [DINO last4 6эпох](../experiments/dino/reports/20260910_dino_duration_large_r01/experiment.json): GPU-запуск зарегистрирован после фактическогоCPUprobePASS; seeds42/43, train5461, прежниеwarm40/scaler/cal500/held3003. Сравнение6/cosine6 против сохранённых3/cosine3,4098updates на модель; score пока нет.

- DINOduration r01 остановлен на историческом first_update equality после первого шага; completedмоделей/score нет. [Две диагностические реплики](../experiments/dino/reports/20260910_dino_duration_first_update_probe_r01/experiment.json) зарегистрированы для измерения actual расхождения, без cal/held.

- DINOlarge error-profile analysis completed all4pairs/same3003: quality recall up4/4, precision down3/4; noisy singleton falsegood39→53,26→32,21→44,16→43 on700objects. Descriptive fixed-binary comparison.

- Duration first-update probe completed2 train-only updates: exactforward,45/76 gradienthashes differ, maxnormdifference2.861e-6. Fixed scalar-only guard registered in [duration r02](../experiments/dino/reports/20260910_dino_duration_large_r02/experiment.json);7CPUtestsPASS, no new score.

- Duration r02 live localGPU verified PID1244073/session44018, seed42 initial guardPASS and192successful/0skippedupdates. Source0c13c003…, configa5b5f5f7… fixed; completionauditor e13b0694… prepared,6CPUtestsPASS. No score yet.

- [Saved DINO warm-head control](../experiments/dino/reports/20260910_dino_large_warm_control_r01/experiment.json): registered; rawcache unnormalized exactly originalwarm input, seeds42/43, samecal500/held3003, nofit. Config8ed307d8…, runner30c7c997… fixed beforeexecution.

- DINO savedwarm control completed8.1s:12.957885/13.183428; last4fine-tuning gains+.309593/+.184800 versus samewarm, quality/defects contributions both positive. ExactCPU checkpointreload all3503; independentaudit preparing.

- Adversarial [single-model priority review](../experiments/baseline_and_other/reports/20260910_single_model_signal_priority_r01/REVIEW.md): old shadedCLIP fusion gains versus weakcontrol are not strongbaseline improvements. One [shaded residual contrast](../experiments/dino/reports/20260910_shaded_clip_residual_r01/experiment.json) in preparation; exacthistoricalbaseline required, no newscore.

- Warmcontrol independent CPUaudit registered: verifier a2401e90…, config446011a4…,4CPUtestsPASS; root reviewed full source beforeexecution.

- Shaded residual final4CPUfits registered: sourcefc48ef20/config57e4925c,3targetedtestsPASS. Require exactly historicalzero raw1521 andbinary, fullshadedcache only, no fit yet.

- Warmcontrol independentCPUauditPASS both3503 raw/binary andmetrics; warm-last4 CI[−.589542,−.057560]/[−.425520,+.056998].

- Shaded final UNEXECUTED preflight repinned after critic provenance fix: source6902f11ee4de / configc8eb83332c6f. Revalidate startup config/input/checkpoint hashes beforecal; same trainingrecipe.

- Durationr02 terminalfailed seed43 normguard, delta1.69277e-5>1.30107e-5; seed42completedcheckpoint+raw retained withoutcal/score. No guard widening. [Deterministic train-only4update probe](../experiments/dino/reports/20260910_dino_deterministic_backward_probe_r01/experiment.json) preregistered; no fullGPUrefit automatic.

- Shaded source completed80.98s: zero13.258241/13.246770 → shaded13.759282/13.428298, delta+.501040/+.181528; bothhistoriczero raw/binary exact. Indepaudit5098c2a1… config8d0e9780… preregistered beforeexecution.

- [Frozen shaded CLIP transfer5890](../experiments/dino/reports/20260910_shaded_clip_frozen5890_r01/experiment.json): registered all4 saved models/recipes, first64cal exact replay and raw/binary staging before remaining5890 labels. No fitting or retuning; reused development data. Independent adversarial review supports this bounded check; mixed full11 stops exact recipe. Source `21731a83018e`, config `433f4a194ae3`.

- Deterministic first-update probe completed bothseeds/4updates: all checked forward, gradient and post-update tensors exact; no heldout targets or score. Durationr02 remains failed; no automatic4GPUfits.
- Shaded residual source independent audit PASS all4×1521 exactraw/binary, zero historical parity, independent counts/AP. Total improvements +0.501040/+0.181528; conditional 95% intervals [+0.175416,+0.846746]/[−0.112945,+0.479078]. No stable-gain or LB claim; frozen5890 transfer is the next registered check.

- Frozen shaded5890 completed (+0.251957/−0.000769); independent audit registered at2026-09-10T04:35:25.689970+00:00, sourced44b13c71c4a/configfd4095dcce68. No further exact-recipe training selected.

- Frozen shaded5890 independent audit PASS: all4 known64 and5890 raw/binary exact; manual component metrics/AP/provenance verified. Total +0.251957/−0.000769 with conditional95% CI [+0.107811,+0.394577]/[−0.125445,+0.120033]. Defect contributions +0.121753/+0.067908 score points retained. Exact full11 recipe not escalated; tiny negative is insufficient positive evidence, not proof the branch is useless. [Outcome and critic response](../experiments/dino/reports/20260910_shaded_clip_frozen5890_r01/adversarial_review/REVIEW.md).

- [Single-model priority review](../experiments/baseline_and_other/reports/20260910_next_single_model_priority_r01/experiment.json): metric inventory corrected for failed pool-unfreeze fold0 replication; outer-safe stack7 teacher construction feasible. New fixed12CPUfit SigLIP distillation comparison in preparation; no new score.

- [Nested Stack7-to-SigLIP distillation](../experiments/siglip/reports/20260910_nested_stack7_distill_r01/experiment.json): fixed12CPUfits registered at2026-09-10T04:55:05.434618+00:00; source809441d2428c, configce6ce5596619; 3outer×2seed×hard/KD,40epochs, no teacher at inference. Root actual63teacher producer contracts+3meta checks PASS,4targetedtestsPASS. No score yet.

- [DINO duration completion r03](../experiments/dino/reports/20260910_dino_duration_completion_r03/experiment.json): registered at2026-09-10T04:57:18.799344+00:00; onepreservedseed42 +onlynewseed43, originalnondeterministicrecipe. Historicalnorm threshold stillreported, completion nowusesvalidcurrentgradients+sampledupdate/data/order/replaycontracts. r02remainsfailed; no scorespeeked. Sourceed158b2c36be, configa449836c9671;3CPUtestsPASS.

- Nested Stack7 distillation producer completed: pooled scores **13.921632 / 13.865476**, matched deltas **+0.648496 / +0.504307**; all six outer/seed contrasts positive in both blocks. Independent CPU audit registered at 2026-09-10T05:09:27.105486+00:00 (source81bc5304898f, config8959e53ea34e); execution pending.

- Nested Stack7 distillation independent audit **PASS**: all12 raw/binary exact, three teacher reconstructions and manual metrics/calibration verified; 29.82s CPU. Seed42 conditional95%CI **[+0.498774,+0.795922]**, seed43 **[+0.357321,+0.655340]**. Retain recipe gain; critic requests fixed label-profile permuted-teacher control before attributing it specifically to object-level knowledge. [Audit](../experiments/siglip/reports/20260910_nested_stack7_distill_r01/independent_audit/REPORT.md).

- DINO duration completion r03 exit0: six-epoch scores **13.382772 / 13.411618**, matched three-epoch deltas **+0.115294 / +0.043390**. Both defect blocks positive, quality seed43 −0.014811 score points. Independent GPU audit registered at 2026-09-10T05:17:28.053017+00:00; source4fa82c5bdbc2, config3b4e32d09199, primary4f6378dec313.

- [Profile-permuted teacher control](../experiments/siglip/reports/20260910_nested_stack7_kd_profile_control_r01/experiment.json): fixed6CPUfits registered at 2026-09-10T05:19:38.630637+00:00; source3ccf0c8269a3, configc658555113c0. Full11profile permutation only, same original initial/order/geometry/KDloss. All3 actual dev-permutation and6 original checkpoint lineage preflightPASS. No measured control score yet.

- DINO duration completion independent audit **PASS**,181.69s, both3503raw maxabs0 and binaryexact. Conditional95% total intervals **[−0.127059,+0.347684] / [−0.198925,+0.275420]**; defect intervals also cross0. Keep positive point estimates and completed models; no evidence for automatic longer-duration sweep. [Audit](../experiments/dino/reports/20260910_dino_duration_completion_r03/independent_audit/results.json).

- Profile-control terminal results: trueKD−permutedKD **+0.810939/+0.600628**; permutedKD−hard **−0.162443/−0.096321**. All6outer/seed trueKD contrasts positive in both metric blocks and all11rawAP columns. Independent CPU audit registered at 2026-09-10T05:26:51.001884+00:00 (source53eacbac3cbb, config71d7b955f0ad), execution pending.

- Profile-control independent audit **PASS** (28.52s, all6raw/binary/maps exact); trueKD−control95%CI **[+0.658437,+0.966463] / [+0.450932,+0.757210]**. Actual originalgain over hard stays **+0.648496/+0.504307**; do not report control contrast as a new model improvement. Next allocation: bounded matchedstudentbackboneadaptation with existing outer-safe teacher. [Audit](../experiments/siglip/reports/20260910_nested_stack7_kd_profile_control_r01/independent_audit/REPORT.md).

- [KD good-error profiles](../experiments/baseline_and_other/reports/20260910_kd_good_error_profiles_r01/experiment.json): read-only actualrescues/losses and held→own-dev k10 frozenvisualsupport registered 2026-09-10T05:37:05.479630+00:00; sourceedc07dc09c71/config1072f8dc0e83. No new fitting or thresholds.

- KD good-error analysis r01 stopped at staleinternalrunnerhash beforelabelread; [r02recovery](../experiments/baseline_and_other/reports/20260910_kd_good_error_profiles_r02/experiment.json) registered 2026-09-10T05:40:35.210541+00:00, allinputhashes actuallyverified. Sameanalysis/source; correctedpinandfreshoutputonly.

- [SigLIP KD continuation probe](../experiments/siglip/reports/20260910_kd_backbone_probe_r01/experiment.json): registered 2026-09-10T05:41:40.692617+00:00; train-only32rows,4updates/arm head-vs-last4 resource/drift check. No score; prepares matched continuation, exactofflineweights and oldstudent pinned.

- KD good-error r02 completed3.376s; independent CPU review PASS, report prose corrected to rescued neighbor medians .30/.35. Good rescues130/124, losses28/46, persistentFN279/302; persistent support .20 vs retained .50. Descriptive only.

- SigLIP KD resource probe exit0: both32-row descriptors exactly historical, both current-GPU initial outputs exact; peak last4 2.872GB,4updates without skips. CPU/GPU head output difference8.106e-5 is execution/batching, not descriptor drift. Fixed four-endpoint matched continuation in preparation.

- [SigLIP KD paired continuation](../experiments/siglip/reports/20260910_kd_backbone_continuation_r01/experiment.json): four fixed GPU fits registered at 2026-09-10T05:59:46.713587+00:00; sourcecc4c81e2d47f, config0c1e8176c992,5CPUtests and both actual parent/report contracts PASS. Outer0 seeds42/43,3epochs B1accum8; sameGPU head control versus last4, all raw/recipes staged before evaluation. No score yet.

- SigLIP KD continuation running locally, verified 2026-09-10T06:01:17.688647+00:00: process1277011/session44158, exact command and CUDA compute PID confirmed. Current stage fixed encoder cache; no model score yet.

- [KD compensated hard-good weights](../experiments/siglip/reports/20260910_nested_stack7_kd_good_weights_r01/experiment.json): six fixed CPU fits registered 2026-09-10T06:05:42.327114+00:00; source02a1e78116e3, config0904946aa585,5tests and actual6historical3map checksPASS. Only quality hard-BCE coefficients redistribute within truegood; unchanged explicit defect/soft coefficients. OriginaltrueKD is control, no new score.

- Matched GPU continuation passed full8964 descriptor equality and both8dev cached/live loss-gradient-state parity exactly. Firsthead endpoint saved after1491successful/0skipped updates; seed42last4 training active. WeightingCPUrun1278404/session12918 has completed all six40epoch fits and is calculating fixed final evaluation.

- KD compensated weights completed325.42s:13.882659/13.977721, trueKD deltas−.038973/+.112245. IndependentCPU audit registered 2026-09-10T06:14:01.207797+00:00, sourced66c00e57a34, config6e57a62e41d0,3testsPASS. Mixedseed result, no automatic escalation.

- Compensated KD weighting independent audit PASS23.00s: six fullraw/binary exact, allmaps/calibration/manualmetrics verified; totalCI[−.121709,+.047732]/[+.017301,+.214246]. Bothseeds lose goodTP; rawqualityAP falls6/6. Keep small defect point gains and originalKD; no further exactweighting sweep.

- [KD teacher/student gap](../experiments/baseline_and_other/reports/20260910_kd_teacher_student_gap_r01/experiment.json): read-only per-target confusion, raw AP and quality cohorts registered 2026-09-10T06:30:26.029623+00:00; source29a3b8f5312e/configbb5bffd388fa. Same three outer held partitions, frozen predictions; no fits, thresholds or oracle splice.

- Teacher/student gap completed0.419s: teacher−KD +0.331186/+0.387342, quality +0.181504/+0.204552 points. Teacher FP467 vs student591/525; teacher is not a recall or per-object upper bound. Read-only descriptive comparison, independent numerical audit pending.

- [Adversarial CPU allocation](../experiments/baseline_and_other/reports/20260910_kd_next_capacity_review_r01/REVIEW.md): no repeated width512/general fusion sweep; one shaded residual on exact current KD proposed. This joint classifier requires two visual encoders. Design reviewed, no new model score.

- Teacher/student gap numerical audit PASS: saved verifier independently matches all6outer/seed and both pooled counts/cohorts/AP. Initial unsaved-command audit retained separately; root read saved verification_r02 source before acceptance.

- [Nested KD plus shaded residual](../experiments/siglip/reports/20260910_nested_stack7_kd_shaded_residual_r01/experiment.json): fixed12CPUfits registered 2026-09-10T06:38:22.040701+00:00; source8ecb4594b4eb/configf7f8f987920e. All12actual historical contracts and3CPUtests PASS. Exactzero KD control, one jointclassifier/two frozenencoders for shaded; no score yet.

- KD shaded comparison running on CPU: PID1285457/session22096 verified 2026-09-10T06:40:02.831712+00:00. First zero40epoch endpoint exactly matches originalKD raw; first shaded fit started. GPU continuation1277011 independently runs finalseed43 last4 training.

- [Next single-encoder signal review](../experiments/baseline_and_other/reports/20260910_next_single_encoder_signal_review_r01/experiment.json): read-only bounded priority review registered 2026-09-10T06:46:31.126725+00:00; verify actual modernVLM/geometry completion before allocating another large branch. No new model metric.

- Single-encoder priority review completed: actual Qwen3-VL4B feature/head/fold0 experiments verified, old LFM queued prose is historical. No third speculative branch selected before current matched GPU KD result; no new score.

- KD+shaded completed12fits/721.876s:13.918321/13.950573, exactKD deltas−.003311/+.085097; bothconditionalCI cross0. Independent12checkpoint CPU audit registered 2026-09-10T06:52:18.469659+00:00, source187af56119a0/configf7c39a493af2; execution pending.

- KD+shaded independent CPU audit PASS: all12fullraw/binary, sixoriginalzero, geometry/calibration/manualF1/AP and2k pairedCI verified. Keep quality point gains+.006605/+.046287 and rawqualityAP+.002752/+.002711; fullmixed candidate not escalated.

- Matched SigLIP KD continuation completed4fits: head13.899143/13.844084 → last413.885877/13.971398, delta−.013266/+.127314; defects+.080701/+.050877 points. IndependentGPU audit registered 2026-09-10T07:00:53.218646+00:00, source0f207b244ad9/configa87bec7a0671. Full comparison mixed, no automatic escalation.

- GPU audit first launch failed beforeCUDA at unbound-startup-spec guard because root launched before hash-binding command finished; producer unaffected. Same-source [audit r02](../experiments/siglip/reports/20260910_kd_backbone_continuation_r01/independent_audit_r02/registration.json) registered 2026-09-10T07:02:07.837742+00:00 with fullybound configa87bec7a0671, fresh output only.

- GPU KD continuation independent r02 audit completed: all4 full raw/binary exact, scores/AP/calibration confirmed; both95%CI include0. Mixed full outcome retained; [audit](../experiments/siglip/reports/20260910_kd_backbone_continuation_r01/independent_audit_r02/results.json).
- [Adapted SigLIP descriptor refit](../experiments/siglip/reports/20260910_kd_adapted_descriptor_refit_r01/experiment.json) registered 2026-09-10T07:19:22.917797+00:00: two B1 frozen last4 cache extractions and four matched originalKD40 heads, outer0 seeds42/43. Exact oldKD raw/binary controls required; preparation only, no measurements.

- Adapted-descriptor extraction started 2026-09-10T07:24:17.129193+00:00, exec76022: seed42 active /43 sequential queue, frozen sourcef303842; configs4aa95ff8/bbc0f247. Actual two-parent hash/schema preflight PASS; CPU refit remains prepared awaiting completed caches and final gates.

- Adapted CPU refit preparation: actual2parent originalKD lineage/scaler/init/all40orders/oldIDs preflight PASS; seven regression checks PASS. Final cache binding still pending; no CPU scores.

- [KD objective priority inventory](../experiments/baseline_and_other/reports/20260910_kd_objective_priority_review_r01/experiment.json) registered 2026-09-10T07:38:02.749653+00:00: read-only actual prior F1/Dice/Tversky/Lovasz/ASL/focal/quality-head results and applicability to currentstrongKD; no model fit or metric recomputation.

- [StrongKD fixed loss allocation](../experiments/siglip/reports/20260910_nested_stack7_kd_metric_allocation_r01/experiment.json) registered 2026-09-10T07:42:58.647904+00:00: six CPUcandidatefits planned, quality.5/defectsupport.5 identically onhard+soft; exactaudited originalKD control. Prior BCE versions negative; no grid or promisedgain.

- Adapted caches both completed/verified8964rows each, GPUexec76022 terminalexit0. FourCPUfits registered 2026-09-10T07:44:26.873869+00:00, sourceb569d7969bb8/configee3d8cdc1b0f; no head score yet.

- [TripoSG sparse surface-response review](../experiments/baseline_and_other/reports/20260910_triposg_surface_response_review_r01/experiment.json) registered 2026-09-10T07:48:33.057961+00:00: officiallicense/code/decodercost and difference from prior encoder-only attempts; research only, no modelmeasurement.

- Adapted-feature KD refit completed4fits/225.782s:13.936182/13.864462 vs exact originalKD13.871080/13.799161, Δ+.065102/+.065301; bothCI include0, bothdefects+, qualitymixed. Independent4checkpoint audit registered 2026-09-10T07:50:24.168559+00:00, sourcec8303a1d211d/config62de4c1f2872; no promotion.

- Adapted KD refit audit PASS: all4fullraw/binary/checkpoint and exactoldKDcontrols, calibration/metrics/AP/2kCI confirmed. Retain bothsmallpositive fullscore/defect effects; no expensiveGPUescalation. [Report](../experiments/siglip/reports/20260910_kd_adapted_descriptor_refit_r01/REPORT.md).

- StrongKD allocation6CPUfits registered 2026-09-10T08:01:46.533158+00:00, source8b4246392e44/configd3bad23de761; actual6parent/input preflightPASS. Onefixedcontrast, noGPU/grid; execution pending.

- Objective inventory completed: actual historical blockweight/softF1/ASL screens allnegative; corrected absence claims. Fixed strongKD allocation now active CPU PID1304083/session36071 verified2026-09-10T08:03:35.666620+00:00; noGPU.

- TripoSG review completed and corrected after transitive-source/adversarial check: requiredDiTBlock source explicitly HunyuanCommunityLicense, so directupstreampilot deferred under permissive-only constraint. No download/runtime/model. Numeric/split objections accepted; [decision](../experiments/baseline_and_other/reports/20260910_triposg_surface_response_review_r01/ADVERSARIAL_DECISION.md).

- StrongKD allocation completed6fits/229.422s, exec36071 terminal0:13.937735/13.911531, originalKD deltas+.016104/+.046055; bothCIinclude0. RawqualityAPall6positive but qualityF1mixed and intersection/scaleAP/F1downbothpooled. Retain smallsignal; independentaudit preparation, no promotion.

- StrongKD allocation independent6checkpointCPUaudit registered2026-09-10T08:09:22.343445+00:00, source923833aa216a/config2ee6d1679e78; rootcorrected2draftschemas beforeexecution, fullybound producerresult andsixcheckpoints.

- StrongKD allocation independentCPUaudit PASS, exec15517 terminal0: all6fullraw/binary, maps/geometry/init/40orders/calibration/manualF1/AP/2kCI agree. Smallpositive pooled result retained, no newsubmission.

- [Raw3D next-information review](../experiments/baseline_and_other/reports/20260910_raw3d_information_priority_r01/experiment.json) registered2026-09-10T08:14:02.084269+00:00: three boundedparallel read-only checks of physicalVAEartifacts/transitivesource eligibility and high-value unmeasuredcontrast. No modelrun or gain.

- [TRELLIS decoder resource16](../experiments/geometry/reports/20260910_trellis_decoder_resource_r01/experiment.json) preparation registered2026-09-10T08:20:12.263093+00:00: sparse-structure fullVAEreconstruction ofsurface64cubed, fixednumerical/resourcegates, no labels/classifier/fullcache. Decoderweightdownload147.6MB authorizedwithingoal, beforeexecutionregistration.

- TRELLIS decoder16GPU execution registered2026-09-10T08:26:19.981072+00:00, source0690d385/config239b2a10, strictdownload74keysverified, source-only independentreview and4CPUtests complete; noGPUresultyet.

- TRELLIS decoder16completed12.579s/GPU841725952B: allnumericgatespass and cachedencoderrepeatsexact. Freshprocess16repeat registered2026-09-10T08:29:07.743943+00:00, samecode/settings/outputnew; cellwiseresidualinformationstillunmeasured. No challenge metric.

- [Layered-depth observability](../experiments/geometry/reports/20260910_layered_depth_observability_r01/experiment.json) registered2026-09-10T08:31:51.231633+00:00: same6cameras nearestdepth vs nextdistinctdepth on4cases+syntheticfixtures; CPUonly, no labels/scores/fullcache. Tests preventcoplanarduplicates/order artifacts.

- Layered-depth CPU4case execution registered 2026-09-10T08:44:59.787966+00:00: nine synthetic tests PASS; Sol source review found config drift risk, fixed before source/config binding. Same6cameras/size256/epsilon1e-5, no labels or score. Source 883cfdfb5b25, config 30921cca15be.

- TRELLIS decoder resource16 completed with fresh-process exact replay: all16 binary grids cellwise exact,14low/2good; continuous margins vary. Do not scale binary anomaly residual; no task score. [Report](../experiments/geometry/reports/20260910_trellis_decoder_resource_r01/REPORT.md).

- Layered-depth observability4case completed4.572s/CPU294MB: all24 nearest masks exact, repeated arrays exact,9synthetic tests PASS. Hidden object visible in second layer; daggeropen still100percent second coverage. No classifier score. [Report](../experiments/geometry/reports/20260910_layered_depth_observability_r01/REPORT.md).

- Raw3D priority review completed with actual artifact inventory and independent criticism. Future fixed first-vs-layered contrast needs matched KD/dev/cal/held;3074cache has no outer0held. [Review](../experiments/baseline_and_other/reports/20260910_raw3d_information_priority_r01/REPORT.md).

- [Layered-depth KD screen](../experiments/siglip/reports/20260910_layered_depth_kd_screen_r01/experiment.json) preparation registered 2026-09-10T08:56:21.032050+00:00: label-free3074 depth summaries then sixmatchedCPUheads onouter1 1030/523/1521; zero/first/layer controls plus currentfullKD reference. No new measurements.

- Layered screen revised beforeexecution after independentcritique: fixedstrongKD4025 + bias-free scalarresidual; zeroarm exactparent, samefirst/layer capacity. Label-free3074 CPUcache registered 2026-09-10T09:02:31.392756+00:00, source714052331450/config5fd199aa8bca,4workers/4summarytestsPASS; classifierstillprepared.

- Layered-depth cache3074 completed 289.462s, maxworkerRSS2220310528B/maxfaces7716438, exec46180terminal0; exactID/row/order/mask-summary checksPASS. Classifier source stillprepared, no score.

- Layered strongKD-residual sixCPUfits registered 2026-09-10T09:16:59.327844+00:00, source34ab5cfc/configca7e10fa. Source audit and actualpreflight PASS; cache complete, zero controlmust exactlyrepeat originalfullKD. No classifier measurement yet.

- [DORA execution path review](../experiments/baseline_and_other/reports/20260910_dora_execution_path_r01/experiment.json) registered 2026-09-10T09:24:23.692759+00:00: bounded actualsource/runtime/FPS/SDPA/weightlicense audit, no download/install/modelrun. Distinct pretrained3D information candidate after mixedscalar depthscreen.

- [Layered-depth residual completed and audited](../experiments/siglip/reports/20260910_layered_depth_kd_screen_r01/REPORT.md): six CPU fits, matched strong KD control; layered-zero Δ +0.007702/−0.077709, layered-first +0.050211/−0.149919 on reused outer1 held1521. All CIs include0. Defect points +0.023659/+0.038643 versus zero, quality down both seeds. Independent six-checkpoint/raw/binary replay PASS; retain partial findings, no full expansion or submission.

- [DORA execution-path review completed](../experiments/baseline_and_other/reports/20260910_dora_execution_path_r01/REPORT.md): existing native FPS runtime verified on CPU, but no DORA forward or weights loaded. Isolated import adapter and bounded source-provenance review remain; Michelangelo caveat unresolved, not an automatic GPL/permissive determination. No metric.

- [Conditional quality expert routing](../experiments/ensembles/reports/20260910_conditional_expert_router_r01/experiment.json): preparation registered 2026-09-10T09:43:17.815940+00:00; own inner-OOF dev only, frozen Stack7 defects, matched global selection control; design under independent review, no model run yet.

- Conditional router18CPUfits registered 2026-09-10T09:57:21.831247+00:00: sourcecf380a6b/config9dde2fe5, tenunit/regressiontests PASS; all84producer and3Stack7 raw/binary preflightreplays exact. Global/score/context,40epochs2seeds, hardprimary/softsecondary, no heldselection.

- Conditional router18fits completed27.350s, exec5290 terminal0. Contexthard13.825059/13.798679 versusStack714.252818; primarydeltas−.427759/−.454139, bothCIsnegative. Context−scorehard+.172069/+.152774 retained; globalhardexactanalyticstatcontrol. TenStack7defectbits preserved; independentoutcomeaudit pending, no promotion.

- Conditional router independent18checkpoint/36hard-soft replay PASS, exec26737 terminal0. Exactsourceindices, originalfloat64hardprobabilities,39calrecipes, manualfullscores/AP/counts/8stratifiedbootstrapCIs verified. Completed historical record; no newsubmission.
