# Отдельный CatBoost для quality

Четыре binary Logloss модели завершены за 173.10 с, CPU4. Признаки, 600 деревьев/depth6/rsm=.125 и train1553/cal500/screen1021 совпадают с r02. Меняется только обучение quality; все десять defect probabilities и бинарных решений точно сохранены от соответствующей r02-модели. Калибровка использует только calibration500.

| Arm | Seed | Score | Δ к совпадающему r02 | Quality F1 | Quality AP |
|---|---:|---:|---:|---:|---:|
| SigLIP+DINO+geometry | 42 | 12.947781 | −.287376 | .658960 | .719769 |
| +Qwen | 42 | 13.437444 | +.222567 | .685358 | .708044 |
| SigLIP+DINO+geometry | 43 | 13.304447 | −.074110 | .674556 | .715699 |
| +Qwen | 43 | 13.195168 | +.057471 | .672414 | .724767 |

У Qwen положительный эффект на обоих seed, mean +.140019, полностью в quality. Без Qwen оба seed ухудшились. Все четыре whole-model результата ниже сильного frozen SigLIP 13.625639/13.546130 на этом screen; пригодность quality-эксперта для его дополнения проверяется отдельно. Среднее всех четырёх Δ равно −.020362 и не подменяет различие двух arms.

Источник: [results.json](results.json), `records[i].screen_metrics`, `delta_vs_matched_r02`, `invariants`. [Карточка](experiment.json), [config](config.json), [command](command.txt). История выбора компонент ограничивает независимость development screen; LB-прирост не измерен.
