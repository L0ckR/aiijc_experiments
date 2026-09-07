# Следующий image-model gate: пространственный сигнал нормалей

## Главный выбор: один SigLIP с foreground-aware dense patch decoder

Сейчас `src/dino_stat_net.py` сводит каждый view к pretrained pooling/CLS и
**mean всех patch tokens**, затем учит head на шести дескрипторах. На96 train
объектах76.18% исходных пикселей — фон (`single19_normal_flip_audit.json`).
Mean уничтожает явное соответствие признака позиции; contextual tokens всё
ещё могут содержать локальные детали, поэтому это гипотеза bottleneck, а не
доказанное объяснение ошибок. Небольшой локальный дефект может затеряться
при агрегации в один descriptor на view.

Рецепт: сохранить пространственные patch tokens существующего SigLIP2,
11 запросов меток направить на patch tokens с маской foreground/долей
foreground в patch и2D позициями. Global descriptor и geometry оставить
в том же jointly trained head, чтобы не потерять scale/общую форму. Не
использовать ансамбль прогнозов. На первом gate encoder frozen, затем только
при устойчивом выигрыше последний блок+decoder supervised fine-tune.

Это **не повтор**: `FrozenQueryHead` в прежнем probe видел всего6 view tokens
и geometry; не видел spatial patches. Patch-max/std меняли безусловную
агрегацию; detailtiles max сводил4crop обратно в один descriptor; local mesh
статистики тоже не давали label-dependent visual localization. Ни один из
этих отрицательных экспериментов не проверяет доступ decoder к spatial map.

Идея согласуется с первоисточником ML-Decoder: queries используют spatial
embeddings, а не только global average pooling. Официальный пример кода
передаёт decoder весь spatial output backbone. Результаты на COCO не являются
ожидаемым F1 этой задачи. [Статья](https://arxiv.org/abs/2111.12933),
[официальный MIT-репозиторий](https://github.com/Alibaba-MIIL/ML_Decoder).

### Дешёвый gate, пока НЕ запущен

1. CPU подготовка occupancy24×24 из train PNG и coarse8×8 spatial bins;
   сохранить full-image occupancy отдельным scalar. Проверить masking пустых
   views, finite masked softmax и invariance к перестановке token+position
   пар; качество не оценивать по attention-картинке.
2. После освобождения GPU — один проход **уже имеющихся разрешённых весов**
   по3074 fixed-screen объектам, сохранить64 spatial bins/view с FP16 token
   vectors1152D и masks/positions. Никаких новых весов/download. 64 tokens —
   бюджетный gate; нулевой результат не отвергает finer576token decoder.
3. Три заранее фиксированных seed42/43/44,8epochs, тот же train/cal/screen.
   Два matched head: spatial candidate и **тот же decoder/число tokens**, где
   все spatial embeddings заменены повторённым mean view embedding. Сохранить
   также обычный pooled-head reference. Так отделяем пространственный сигнал
   от количества параметров. Не менять loss/geometry/augmentation вместе.
4. Предварительный promotion gate: положительный delta против matched control
   во всех3seeds, средний >=0.15 балла и без падения quality AP. Thresholds
   только calibration,8-я эпоха фиксирована. Затем expanded train и другая
   исходная fold-конфигурация; не обещать LB по reused screen.

Ресурсы — оценки, не benchmark: cache64tokens =2.53GiB; все576tokens =22.80GiB.
One-pass feature extraction предположительно3–10min GPU, не новый end-to-end
цикл; ограничить время10min после32object smoke. Основание порядка величины:
существующий five-crop SigLIP проход3074 объектов занимал~16min. Decoder CPU
3threads ориентировочно2–15min на3seeds×2heads; сначала time один epoch и
hard budget30min. VRAM будущего extraction bounded view_chunk1 и прежняя
проверенная SigLIP FP16 схема; абсолютный пик требует отдельного smoke.

## Резерв: foreground-only masked normal prediction + обучение patch_embed

Если spatial gate бесполезен, следующий новый **обучающий сигнал** — masked
normal reconstruction на TRAIN-fold PNG. Инициализировать существующий
DINO-B/SigLIP, учить patch projection+ранние блоки и маленький decoder
восстанавливать normal vector скрытых foreground patches. Loss angular +
foreground mask BCE, background не должен доминировать reconstruction loss.
Это domain-adaptive pretraining, а не использование reconstruction error как
самой метки quality. Дефекты из training нельзя объявлять clean: реконструкция
не содержит гарантированной семантики «хорошо/плохо».

В текущем all27-block SigLIP fine-tune patch embedding оставался frozen
(`reports/fast_idea_validation.md`, Full-depth SigLIP2 adaptation). Перестановка
loss/head/crop, frozen3D pretraining и PointMAE stem этого не проверяют.
Поскольку raw normal maps не природные RGB-фотографии, trainable low-level
кодирование и dense geometric objective могут помочь; это вывод из структуры
задачи, не установленный результат. MAE показывает метод masked reconstruction
и лёгкий decoder; его успех на natural-image benchmarks здесь не гарантия.
[Первоисточник MAE](https://arxiv.org/abs/2111.06377),
[официальный код](https://github.com/facebookresearch/mae). Новые MAE веса для
этого gate не нужны; лицензия сторонних весов не предполагается автоматически.

Gate: train-fold only512 объектов×6views, resolution224, 1000 optimizer steps,
фиксированный mask ratio0.5 среди foreground patches; сравнить с **тем же**
backbone, обученным1000steps только downstream BCE и trainable patch_embed,
после чего одинаковый frozen-head screen. Сначала8-step gradient/memory smoke.
Этот gate дороже и слабее по ожидаемой отдаче: ориентир20–90min GPU на путь,
hard budget90min,8–12GB с checkpointing — оценка, требуется smoke. Не запускать
до результата первого gate. Uniform masking76% белого фона и оценка только
reconstruction loss были бы недостаточным тестом downstream гипотезы.

## Почему разрыв14→19 нельзя закрыть следующей мелкой абляцией

Лучший проверенный metric SigLIP даёт F1quality=.72516 и F1defects=.70365,
score14.28807. Для19 нужна сумма F1>1.9: обе составляющие>0.9 и обычно около.95.
Даже идеальная одна составляющая при сохранении второй не достигает19.
Quality AP=.79273 при prevalence~15% показывает реальные ошибки ранжирования;
ROC-AUC=.955 не означает F1=.955. Same-row калибровка добавляет лишь~.176 балла,
поэтому ещё4.7 балла не скрыты только в thresholds.

Два вероятных механизма: domain mismatch входных normal maps к natural-image
pretraining и потеря явного spatial evidence до head. Оба ещё нужно доказать
controlled experiments; возможны также неоднозначность меток/невидимость
части3D дефектов по6views. Консистентность quality=нет дефектов сама по себе
**не доказывает** отсутствие label noise. Старый cyan flip действительно
портил фон, но текущий SigLIP finetune был no-flip, так что один этот баг не
объясняет его14.3. Никакая приведённая публикация не обосновывает прогноз19.

Проверено2026-09-06. Downloads, GPU jobs и внешние изменения не выполнялись.
