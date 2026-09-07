# Одна дополнительная эпоха головы без LoRA

Контроль завершён за 278.97 с. Загружены точные warm head и train order основного SigLIP depth-run; backbone полностью заморожен, все адаптеры отключены. До обучения image-path probabilities точно воспроизведены: max abs 0, IDs и labels совпадают. Head-only получил те же 389 обновлений, batch1/accum4, LR1e-4, weight decay .01, BCE sqrt positive weights и поток RNG/dropout.

| Вариант | Score | Δ к head-only |
|---|---:|---:|
| Warm | 13.669082 | +.138249 |
| Head-only extra epoch | 13.530833 | 0 |
| Last4 head+LoRA | 13.547402 | +.016568 |
| All27 head+LoRA | 13.325482 | −.205351 |

Дополнительное обучение головы само ухудшает этот screen. Оно объясняет часть падения относительно warm, но не устраняет отрицательный результат all27: он хуже и head-only. Last4 лишь незначительно выше head-only и всё ещё ниже warm. Это диагностическая поправка к интерпретации, не новый кандидат на прирост.

Калибровка только cal500, оценка screen1021 повторно используется в кампании. Источник: [results.json](results.json), `head_only.metrics.score`, `comparisons`, `warm_probability_parity`; [config](config.json), [command](command.txt), [provenance](provenance.json). Checkpoint и NPZ сохранены.
