# Независимый adversarial review: conditional expert router

Дата: 2026-09-10. Роль: отдельный критик, не реализующий router. Прочитаны зарегистрированная карточка, первичный seven-source error-overlap и прежние quality-head результаты. ML не запускался; меняется только этот review. Проверка реализации, происхождения массивов и численного replay остаётся за отдельным аудитором.

**Решение: GO для одного ограниченного CPU-эксперимента после явного закрепления условий ниже.** Это проверка обучаемого выбора эксперта, а не повтор обычной unrestricted quality-head. Положительный oracle-разбор оправдывает вопрос, но не обещает выигрыш над Stack7. Предлагаемый список из трёх arms достаточен; сетка objective/архитектур сейчас не нужна.

## Что именно проверяется

Для каждого объекта есть семь фиксированных producer quality probabilities `p_i`, а router выдаёт `w=softmax(g(x))`. Loss `sum_i w_i * BCE(y,p_i)` соответствует ожидаемой ошибке при выборе одного эксперта. Это уместный surrogate для заранее объявленного primary hard action `argmax(w)`.

`BCE(y,sum_i w_i*p_i)` — иной objective: он оптимизирует мягкое объединение вероятностей. По неравенству Йенсена он не больше ожидаемого expert BCE и может предпочитать смешанные ответы, которые не характеризуют качество hard selection. Не смешивать эти objectives и не выбирать между ними по результатам held. Для текущего вопроса оставить **expected expert BCE**; soft mixture только вторичная диагностика с отдельным заранее объявленным cal-only threshold.

Есть существенная граница интерпретации: при `y=1` минимальный individual BCE всегда у максимального `p_i`; при `y=0` — у минимального. Таким образом, router учится условному выбору уверенного score, а не получает независимую метку «этот эксперт понимает данный тип меша». Это не утечка, когда y используется только в own-dev loss, но успешный score ещё не доказывает семантической специализации. В частности, выбор наиболее уверенного эксперта с плохой калибровкой может уменьшить train loss и ухудшить held F1.

Предыдущие raw87-головы использовали семь quality logits и напрямую предсказывали y; новый опыт отличается ограничением ответа семью действиями, expected-risk loss, всеми77 cross-label logits и новым frozen visual context. Если убрать эти отличия и обучить произвольный новый quality logit, получится повтор уже отрицательного семейства.

## Один фиксированный малый протокол

1. **Три arms, три outer, два seed, ровно40 эпох.** Global: семь trainable bias. Logits: один affine layer `77→7`. Context: один affine layer `(77+87+2304)→7`. Softmax temperature1. Без hidden MLP, trainable encoder, дополнительных losses, entropy schedule и early stopping. Это ограничивает заведомо слабый для объёма dev высокоразмерный контроль примерно17.3k параметрами. Выбрать один learning-rate/L2/batch recipe до fit и сохранить его; review не предлагает их сетку.
2. **Единое исходное состояние.** Все gate matrices и biases нулевые: uniform weights и одинаковый initial hard action во всех arms. Seed42/43 меняют сохранённые порядки минибатчей; такая репликация проверяет порядок оптимизации, а не разные random initializations. Canonical producer order неизменен. Tie rule: минимальный индекс в этом порядке. Численные tie tolerance не подбирать после просмотра исходов.
3. **Преобразования только own-dev.** Для входных logits и BCE использовать заранее фиксированный clamp, например `eps=1e-6`. Clamp не превращать в learned calibration. Все feature columns фиксированы; median fill и standardization оцениваются только на dev; постоянные columns получают scale1. Не выполнять supervised feature selection/PCA по cal/held. Нормализации77 общие для logits/context, raw87/visual context добавляются только в третьем arm. Проверить масштабы и конечность до fit.
4. **Loss и выбранный ответ.** Expert probabilities detached; градиенты только в gate. Обучать на полном own-dev распределении объектов с ordinary mean expected BCE, без oracle-derived oversampling. Hard score — исходная raw quality probability выбранного эксперта. Soft score — взвешенная сумма тех же probabilities. Quality threshold каждого объявленного score выбирается только на own-cal после сохранения gate checkpoint и всех raw scores. Не применять дополнительное product/max-согласование: это уже изменило бы действие router. Десять конечных defect bits брать у сохранённого Stack7 без изменений.
5. **Нулевая и константная проверки.** До обучения uniform weights одинаковы между arms. Bias-only hard selector дополнительно сопоставить с аналитическим `argmin_i mean_dev BCE(y,p_i)`; это бесплатный диагностический fixed-expert reference. Если optimizer выбрал иной source, показать различие и риск недооптимизированного global контроля; не объявлять превосходство dynamic-routing только над таким слабым контролем. Аналитический reference не подбирать по cal/held F1.
6. **Основные сравнения заранее.** Primary endpoint — hard-context минус точный Stack7 по pooled8964 score, отдельно42/43. Вторые matched comparisons: hard-context−hard-logits для добавочной пользы контекста и hard-logits−hard-global для условного выбора. Global analytic reference также публикуется. Все arms и оба soft endpoints сохраняются; нельзя после опыта заменить primary на лучший arm или soft output.

Zero initialization не блокирует обучение: градиент каждого gate-logit при uniform weights пропорционален разности данного expert BCE и среднего BCE. Но если все expert probabilities одинаковы, маршрутизация на этом объекте неинформативна — это нужно покрыть отдельным численным тестом.

## Lineage: условия до первого fit

- Router train — **own outer-dev inner-OOF** probabilities каждого из семи producers. Для каждого dev ID producer должен исключать его из своего supervised fit и внутренних supervised selection/calibration шагов. Нельзя заменять эти массивы concatenated outer-held probabilities: это другой уровень cross-fitting и потенциальное обучение router на данных текущего outer-held через producers.
- Cal/held — соответствующие own-dev-refit producers, с тем же каноническим порядком источников и11 labels. Inner-OOF→dev-refit меняет размер обучения producers и распределение scores; корректная вложенность не устраняет этот shift. Сохранять role-specific source ranges/means и диагностировать его без перенастройки по held.
- Frozen SigLIP2304 — исключительно исходный **не дообученный на challenge labels** pretrained encoder/cache. Адаптированный outer0 SigLIP cache для этой цели неприемлем в outer1/2. Для среднего шести видов нужны exact cache path, model/revision/source hashes, IDs и порядок views. Само слово frozen недостаточно: supervised fine-tuned encoder тоже может быть frozen при инференсе.
- Raw87 должны содержать только доступные из исходного меша признаки, без targets, split-derived error statistics, OOF-neighbor labels или posthoc oracle counters. Normalizer fit только own-dev. Сохранить column manifest, исходные hashes и shape2468.
- Excluding Stack7 from seven train actions разумно: его собственная meta prediction на dev может быть in-sample для meta learner. При этом Stack7 **обязателен как exact external baseline** на cal/held. Отсутствие восьмого action означает, что router может потерять правильные ответы, доступные только метамодели; это не повод незаметно добавить posthoc fallback.
- До чтения held labels должны быть завершены fits, записаны model/source/input/order hashes, raw gate weights, selected-source indices, hard/soft scores, cal recipes и binaries. Auditor отдельно подтверждает порядок операций и отсутствие label-bearing derived context.

## Главные диагностические проверки

**Collapse не равен автоматически failure.** Expected expert BCE линеен по w и естественно поощряет крайнее действие. Сохранять выборы/средние веса всех7sources, entropy и top1−top2 margin по dev/cal/held. Постоянный selector допустим, но тогда данных об обученной условной маршрутизации нет. Нельзя после collapse добавлять entropy penalty/другую температуру в этот же опыт.

**Hard discontinuity существенна.** При почти равных gate scores малые numerical differences меняют выбранного эксперта, даже если soft mixture почти не меняется. Независимый CPU replay должен сравнить gate weights с заранее выбранным tolerance, но **source indices и конечные binaries точно**. Если индексы нестабильны, resource/numerical gate не пройден; soft score не спасает primary задним числом.

**Oracle 638/801 не относится буквально к текущему action space.** Старый результат использует отдельно калиброванные/reconciled expert binaries, а текущий router выбирает raw probability и применяет собственный общий threshold. Старый oracle ещё сохраняет правильный Stack7 action. Поэтому его нельзя выдавать за attainable ceiling или denominator «router освоил X% доступных исправлений» без нового строго соответствующего диагностического определения. Новый oracle не использовать для fitting, calibration или action selection.

Сохранить TP/FP/FN quality, AP raw hard/soft, все десять exact defect columns, исправленные/созданные ошибки относительно Stack7. Отдельно — изменения в случаях disagreement/unanimity, но без обучения на выбранном по held ошибкам subset. Эти счётчики объясняют цену выигрыша; они не создают новых subgroup promotion rules.

## Продвижение и границы вывода

Для сравнения с Stack7 полный score delta должен точно равняться `10*delta quality F1`, так как defect block зафиксирован. Сначала воспроизвести Stack7 **14.252818** на8964 и его прежние binaries. Для paired bootstrap сохранять пары объектов, стратификацию поouter и отдельно считать каждыйseed; два seed не удваивают число независимых объектов.

Два положительных pooled point estimates поддержат ограниченную последующую проверку, но не докажут независимое улучшение: development folds многократно использованы. До автоматического refit/submission результата этого первого опыта недостаточно; особенно если CI пересекают0 или улучшение создаёт только одинouter. Положительный context−global при проигрыше Stack7 означает обученную полезную маршрутизацию в ограниченном action space, **но не новый лучший метод**. Положительный soft при отрицательном hard означает перспективу soft ensemble, **но не успех заявленного hard selector**. Смешанный/отрицательный primary сохраняется как результат; не запускать rescue-grid.

Root должен записать принятые/отклонённые положения и точные фиксированные численные настройки перед fit. Это внутренний design review, не дополнительный запрос разрешения пользователю.
