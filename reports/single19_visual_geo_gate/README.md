# Visual-conditioned geometry: слабый положительный screening result

Новый обратный к прежнему FiLM механизм: один FrozenViewHead использует pooled mean/max/std projected visual features, чтобы масштабировать128D geometry representation через `1+tanh(Linear(...))`. Gate weights/bias инициализированы нулями. Дополнительный linear создаётся с сохранением RNG: исходные base weights и начальные train-mode logits совпадают точно. Это изменение использования существующих geometry features, не добавление нового сигнала или ensemble.

Matched control содержит ровно те же параметры, но получает нулевой visual condition; он может учить только sample-independent bias scaling. Оба варианта имеют одинаковые train/calibration/screen IDs, preprocessing, initialization, batch64,8фиксированных эпох и seeds42/43. CPU2потока, GPU отключён. Общий `screen_feature_ideas.py` не изменялся.

| Seed | Zero-condition | Visual-condition | Delta score | Delta quality AP |
|---|---:|---:|---:|---:|
|42|13.646194|13.663217|+0.017022|+0.001612|
|43|13.498242|13.762801|+0.264559|−0.001640|

Средняя delta **+0.140791**, paired row bootstrap95% **[−0.028164,+0.316295]**. Средний прирост quality AP≈−0.000014, то есть практически нулевой. Средняя F1quality+0.009165, lowpoly+0.026611, simple+0.005923; open−0.010024 и abstract−0.010676. Trainloss сохраняется чуть выше у candidate в конце, но без устойчивого улучшения ranking это не подтверждает полезную регуляризацию.

Вывод: оба seed положительны по thresholded score, однако эффект преимущественно во втором seed, CI включает0, quality AP не улучшается. Это основание максимум для заранее фиксированного независимого CPU confirmation, **не для немедленного GPU/full-refit или заявления нового лучшего single**. Screen многократно использован; абсолютные scores не сравниваются напрямую с fold0single14.288070.

Проверка:3 новых unit tests PASS — exact base state/RNG/logits, control invariance, candidate visual gradients и их отсутствие у zero-condition weights. Train/calibration isolation проверяется загрузчиком; calibrator видит только calibration labels. `paired_audit.json` использует уже сохранённые пороги, без нового подбора. Source: `src/single19_visual_geo_gate.py`, runner `scripts/single19_visual_geo_gate.py`; полные probabilities, thresholds, scaler/schema и weights сохранены в `zero/` и `visual/`.
