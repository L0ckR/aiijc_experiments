# Qwen поверх объединённых сырых признаков

Завершены четыре CPU-модели за 452.86 с: CatBoost MultiLogloss, 600 деревьев, depth6, rsm=.125, четыре потока. Train1553/calibration500/screen1021; пороги и quality blend выбираются только на calibration. Признаки без PCA: pooled SigLIP+DINO+geometry (13 822), либо те же плюс Qwen (18 430).

| Seed | SigLIP+DINO+geometry | +Qwen | Δscore |
|---|---:|---:|---:|
| 42 | 13.235158 | 13.214877 | −.020280 |
| 43 | 13.378557 | 13.137696 | −.240861 |

Mean Δ −.130571: дополнение Qwen не улучшило этот более сильный CatBoost. Прежний положительный опыт Qwen против одной геометрии сохранён; у него другой контроль. Рецепт r01 без rsm остановлен по времени до первого score, поэтому не считается отрицательным результатом модели. r02 зафиксирован до метрик после resource interruption.

Первичные измерения: [results.json](results.json), `records[i].screen_metrics.score` и `delta_qwen_minus_control`. [Конфигурация](config.json), [команда](command.txt), [карточка](experiment.json). Per-arm NPZ/CBM и промежуточные результаты сохранены. Это повторно используемый development screen, не LB.
