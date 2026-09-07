# Отдельная SigLIP модель с точным совместным распределением дефектов

Новый обучаемый рецепт: FrozenViewHead выдаёт 11 objectwise потенциалов;
они задают энергию всех 1024 возможных комбинаций десяти дефектов.
К энергии добавляются train-only эмпирический prior с Laplace0.1 и45
обучаемых глобальных попарных потенциалов. Softmax даёт одно совместное
распределение; маргинализация — 11 вероятностей, quality точно равен
вероятности пустой комбинации. Не ансамбль отдельных моделей.

Это отличается от прежнего линейного classifier-chain пробника и posthoc
product/max. Все8964 строки train строго удовлетворяют quality=отсутствие
дефектов; prior fit использует только learning split. Оптимизируется marginal
BCE с прежними sqrt positive weights плюс0.1 joint cross-entropy. Backbone
заморожен, исходные src и запущенное GPU обучение не изменены.

Протокол: исторический compact screen1536 train/512cal/rest screen,
затем expanded: полный fold2 train, прежние512cal из fold1, остальной fold1
screen. Fold0 исключён. Фиксированная восьмая эпоха, seeds42/43; expanded
заранее расширен до42/43/44/45. Head, optimizer, LR, scheduler и геометрия
совпадают с independent BCE control. Пороги/alpha/rule fit только calibration.
Исторический reuse fold1 делает это development screen, не pristine holdout.

Compact обычная postprocessing calibration: independent13.625639/13.546130,
joint13.411056/13.714271 — смешанный эффект. Direct thresholds joint
13.663658/13.637643 против direct independent13.403048/13.569145.
Совместной модели не нужен product/max для вывода quality; поэтому до expanded
зафиксирован главный comparison joint direct против standard independent.
Сравнение direct-vs-direct тоже сохраняется; нельзя выбирать лучший способ
по каждой отдельной screen выборке.

Математическая smoke-проверка:1024 уникальных состояний, сумма joint=1,
quality=P(empty), верхняя граница Frechet, finite gradients — PASS.
Control compact в точности воспроизвёл исторические13.625639/13.546130.
Запуск CPU ограничен3 потоками; GPU не использовался.

Численные expanded результаты находятся в single19_head_joint_expanded/results.json.

## Завершённый expanded контроль

|seed|Independent standard|Joint direct|delta|Independent direct|
|---|---:|---:|---:|---:|
|42|13.568228|13.833646|+0.265418|13.873032|
|43|13.918960|13.838811|-0.080149|13.917823|
|44|13.765339|13.774680|+0.009341|13.785526|
|45|13.815643|13.915948|+0.100305|13.545389|

Средний delta +0.073729; положительных seeds 3/4. CPU wall time 82.7s.

Вывод: mixed результат, рецепт не продвигается в GPU/full-refit. Изменение совместного распределения не решило основной недостаток признаков/ранжирования и не приблизило балл к19. Компактный положительный эффект direct joint не выдержал расширенного контроля.
