# SigLIP metric fine-tune fold1: промежуточная эпоха1

Сохранён только CSV вероятностей (499527bytes), без весов. SHA256 и время snapshot находятся в `snapshot.json`; исходное обучение трёх эпох ещё продолжается. Это не итоговый checkpoint кампании.

| Fold1 /2965rows | Cross-calibrated score | Same-row tuned | Quality F1 cross-cal | Defects F1 cross-cal | Raw quality AP |
|---|---:|---:|---:|---:|---:|
| Frozen BCE head | 14.182089 | 14.424238 | 0.735388 | 0.682821 | 0.814932 |
| Metric fine-tune epoch1 | 14.232869 | 14.536752 | 0.732609 | 0.690678 | 0.834484 |

Парная delta score +0.050780, bootstrap95%[-0.180725,+0.319925]. Quality AP растёт на0.019551; quality ROC-AUC0.953834→0.956875. При этом cross-calibrated quality F1 немного снижается. Существенного подтверждённого выигрыша по общей метрике пока нет.

Сравнение выполнено `compare_single_models.py --fold1` на точном одном множестве validation IDs. Пороги и quality rule кросс-калиброваны внутри fold1. В `ranking.json` — метрики ранжирования исходных вероятностей без нового подбора порогов.

**Контроль — frozen BCE head, не matched BCE fine-tune.** Прирост нельзя приписывать только metric objective: изменилась также обученность encoder. BCE fine-tune контроль ещё pending. Scores fold0 и fold1 не являются парным сравнением; текущие значения не доказывают превосходство или ухудшение относительно fold0 single14.288070. Все оценки остаются development, без новой информации LB.
