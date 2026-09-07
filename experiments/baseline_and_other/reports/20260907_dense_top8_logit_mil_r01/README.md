# Top8 patch-logit MIL

Четыре CPU4 модели завершены за 226.77 с, peak RSS 4.56 GB. Использованы существующие 384 пространственные SigLIP ячейки на объект и совпадающие глобальные признаки; новые изображения/вектора не извлекались. Все 3074×6×2304 FP16 глобальные значения и IDs проверены на точное совпадение с сильным SigLIP cache.

Модель добавляет foreground-masked top8 mean из per-cell 11 logits к глобальной голове. Совпадающий zero-контроль сохраняет trainable label bias, а occupancy=0 маскирует все пространственные ячейки. Это контроль с дополнительным постоянным смещением, не буквальное удаление ветви. Одинаковы initialization, RNG, batch64, 8 эпох, loss, optimizer и train1553/cal500/screen1021.

| Seed | Bias control | Top8 | Δscore | Conditional 95% CI |
|---|---:|---:|---:|---|
| 42 | 13.411325 | 13.566921 | +.155596 | [−.023633, +.370584] |
| 43 | 13.780778 | 13.517906 | −.262872 | [−.593336, +.030251] |

Mean Δ −.053638, устойчивого эффекта нет. Quality AP вырос на .007785/.006005, но quality F1 изменился +.013746/−.022052. Оба абсолютных top8 score ниже frozen selected SigLIP 13.625639/13.546130; это вторичное сравнение с другой graph/RNG history, не matched control. Положительный seed42 сохранён вместе с отрицательным seed43, рецепт не продвигается.

Источники: [results.json](results.json), `records[i].metrics`, `paired`; [config](config.json), [command](command.txt), [карточка](experiment.json). Per-arm NPZ/heads сохранены. Три deterministic теста проверяют маску фона, малый/пустой foreground и точный zero-init residual с ненулевым градиентом. Запуск: `.venv/bin/python -m unittest discover -s tests -p 'test_dense_topk_mil.py'`. [Независимый replay](INDEPENDENT_AUDIT.md) воспроизводит все четыре score, calibration и bootstrap интервалы.
