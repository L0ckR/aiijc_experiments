# FP32 проекция ответов Qwen

Запуск завершён за 755.75 с без обучения. Сохранённые SFT-адаптеры, hidden states, вопросы, batch8 и веса двух vocabulary rows одинаковы. Меняется только точность последней проекции, TF32 выключен. Пороги каждой ветви обучены на calibration500; screen1021 повторно использовался в кампании.

| Seed | BF16 score | FP32 score | Δ | Quality AP, BF16 → FP32 | Уникальных quality p |
|---|---:|---:|---:|---|---|
| 42 | 9.644945 | 9.700038 | +.055093 | .399972 → .420979 | 22 → 1020 |
| 43 | 9.564143 | 9.476405 | −.087738 | .419828 → .431659 | 40 → 1021 |

BF16 точно воспроизвёл прежние probabilities: max absolute difference 0 для обоих seed. FP32 устраняет грубую дискретизацию, но mean Δscore −.016322; quality F1 не улучшился. Этот SFT-рецепт не продвигается. Результат не относится к официальным весам VLM³, которые не были доступны.

Источники: [results.json](results.json), `records[i].arms.*.metrics.score`, `quality_ap`, `unique_screen_probabilities`; [config](config.json), [command](command.txt), [карточка](experiment.json). Два CPU-теста численной проекции пройдены. NPZ содержат IDs, истинные labels и обе матрицы вероятностей для replay.
