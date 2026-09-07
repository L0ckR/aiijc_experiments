# Learned view covariance: gate rejected

Явная off-diagonal covariance по шести видам не улучшила single head. Оба score delta и оба quality AP delta отрицательны. GPU/full training не назначается.

|Seed|Control|Covariance|Δscore|Δquality AP|
|---|---:|---:|---:|---:|
|42|13.325875|13.043004|-0.282871|-0.004941|
|43|13.619748|13.446912|-0.172836|-0.000633|

Средняя Δscore **-0.227854**, paired row bootstrap95% **[-0.478290, -0.032461]**. Обучение четырёх heads заняло36.6с при максимум2 CPU-потоках.

До обучения зафиксирован критерий: meanΔ≥0.15, выигрыш2/2seeds, quality AP не снижается ни на одном seed. Все условия провалены.

Механизм: unchanged FrozenViewHead плюс rank16 обучаемая проекция, centered covariance каналов по6view tokens,120 off-diagonal элементов, LayerNorm и zero-initialized11-logit residual. Контроль содержит те же параметры/init/RNG, но вся residual contribution принудительно равна нулю. Четыре теста PASS: exact initial logits/RNG против base/control, строгий zero после изменения branch weights, view permutation invariance, finite nonzero gradients и нулевая covariance одинаковых видов. Padding отсутствует в cached6-view входах; неверное число видов отвергается.

Протокол: точные1553train/500calibration/1021screen из прежнего manifest, folds2train/1cal+screen, seeds42/43,8fixedepochs,batch64, metric BCE и train-only positive/support weights. Геометрический preprocessing fit только train; thresholds/quality rule fit только calibration. Controls точно воспроизводят исторические metric BCE scores13.325875/13.619748. Всеcal/screen probabilities, thresholds, IDs, geometry scalers и trained heads сохранены. Bootstrap фиксирует выбранные thresholds и conditioning на обученных моделях; reused development screen не является новым независимым holdout.

Первая прерванная попытка zeroed-input control позволяла residual bias обучаться. Она сохранена отдельно в ../single19_view_pool_superseded_control и полностью исключена из данного сравнения. Новый контроль зафиксирован по явному уточнению root; результаты этой попытки не использовались для выбора covariance hyperparameters.

Ранее обучаемый per-label view attention уже присутствовал в baseline; query-head, cross-view Transformer, ordered views и positional variants проверялись раньше. Подробные факты и scores: ../single19_view_pool_history.md. Эта ветка проверила другой inductive bias, но не дала нового сигнала для цели>19.
