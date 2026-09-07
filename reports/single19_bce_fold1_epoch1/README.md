# Matched SigLIP fold1 epoch1: metric vs BCE

Снимок вероятностей, history и config сделан2026-09-06T14:22:56UTC. История до и после копирования совпала и содержала ровно одну эпоху1. Пересчитанный same-row BCE score14.355010 совпал с history. SHA256 всех трёх файлов сохранены в `snapshot.json`; веса не копировались, запущенное обучение не изменялось.

| Fold1,2965rows | Cross-calibrated | Same-row tuned | Quality F1 cross-cal | Defects F1 cross-cal | Raw quality AP |
|---|---:|---:|---:|---:|---:|
| Frozen BCE head | 14.182089 | 14.424238 | 0.735388 | 0.682821 | 0.814932 |
| BCE fine-tune epoch1 | 14.020223 | 14.355010 | 0.718526 | 0.683496 | 0.823248 |
| Metric fine-tune epoch1 | 14.232869 | 14.536752 | 0.732609 | 0.690678 | 0.834484 |

Парные сравнения штатным `compare_single_models.py --fold1`:

- Metric vs matched BCE fine-tune: **+0.212645**, bootstrap95%[-0.006982,+0.395110].
- BCE fine-tune vs frozen head: **-0.161866**, bootstrap95%[-0.409679,+0.076463].
- Metric fine-tune vs frozen head: **+0.050780**, bootstrap95%[-0.180725,+0.319925], из предыдущего epoch1 audit.

Quality raw AP metric выше BCEfine на0.011235; BCEfine выше frozen на0.008316. ROC-AUC соответственно0.956875,0.955733,0.953834. Улучшение ранжирования не превращается автоматически в стабильный thresholded F1.

Recipe configs совпадают по backbone, исходному headfold1,3эпохам,4trainableblocks, batch1, accumulation8, gradscale1024, workers2. Отличаются loss и output; старый metric config не содержит добавленное позже поле normal_flip, BCE явно false — оба без flip. Это matched objective comparison на одной первой эпохе, гораздо корректнее прежнего сравнения fine-tune против frozen head.

**Вывод:** metric objective перспективнее BCEfine на epoch1, но парный интервал пока включает0, а выигрыш над frozen head мал. Оба трёхэпоховых обучения ещё продолжаются. Нельзя выбирать окончательный рецепт по промежуточному checkpoint или сравнивать fold0/fold1 как парные результаты. Калибровка проведена на других частях того же development fold; независимый test/LB не измерен.

Артефакты: `metric_vs_bce.json`, `bce_vs_frozen.json`, `ranking.json`; metric snapshot находится в соседнем `single19_metric_fold1_epoch1/`.
