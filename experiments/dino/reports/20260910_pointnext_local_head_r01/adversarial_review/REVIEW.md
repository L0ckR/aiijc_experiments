# PointNeXt local head: критическая проверка перед fit

10.09.2026. Проверены реальные `src/pointnext_local_residual_head.py`, `scripts/train_pointnext_local_head_r01.py`, тесты, config и порядок ID cache. Код, данные, процессы, GPU и обучение рецензент не менял. Создан только этот review.

**Вывод:** после исправлений root/Terra новых ошибок исполнения или контроля не обнаружено. Fit должен использовать completed cache с обязательными SHA; наличие части массивов не удовлетворяет этому условию. Source review не является выполненными шестью моделями или численным replay их checkpoint.

## 1. Исправлен принципиальный контракт модели

Первый draft добавлял отдельные11 logits, хотя был заявлен512-D feature residual перед общим выходным слоем. Теперь image+geometry путь повторяет default `FrozenViewHead(width256)`, point-ветка даёт512-D residual, а `base.global_head[5]` является **общим Linear512→11** для суммы базового hidden и point residual. Прежний image per-label attention contribution сохраняется. Это единый совместно обучаемый classifier.

Root также устранил пропущенные нелинейности: принят GELU после суммы local1024→128 и XYZ3→128, GELU после nativeglobal1024→128 и GELU после residual512→512. Промежуточная реализация `GELU(local)+GELU(XYZ)` отличается от принятого `GELU(local+XYZ)` и не должна запускаться вместо него. Конечные SHA фиксируются ниже после окончательного repin.

## 2. Zero и matched mean/local проверяются по функции

В zero режиме ранний выход возвращает исходный base output; point branch вообще не вычисляется. Она не имеет dropout, поэтому не потребляет RNG исходного image path. Тест `test_zero_residual_is_exact_frozen_view_head_and_gradients_in_train_mode` сравнивает точные train-mode logits и градиенты всех base parameters при одинаковом dropout RNG. Это сильнее одной проверки eval-output.

Mean и local получают одинаковые XYZ, native global, masks, normalization, архитектуру, число параметров и общий initial state внутри seed. Различаются только настоящие64local tokens и повторённое arithmetic mean того же stage. У zero в args могут оставаться настоящие point arrays, но они не влияют на forward из-за раннего выхода; название zero относится к **влиянию source**, а не к обещанию, что все входные buffers физически занулены.

## 3. Исправлены loader, нормализация и учёт исполнения

`point_required_paths` формирует четыре `.npy`, отдельно `ids.csv` и `complete.json`; прежних ошибочных `ids.csv.npy`/`complete.json.npy` нет. У3074 фактически записанных IDs порядок точно совпал с фиксированным head manifest, проверка проведена без target labels. Loader требует полный набор artifact hashes и completed label-blind cache, проверяет формы64×1024/64×3/1024/64, конечность значений и наличие valid tokens.

Point mean/std считаются только по первым1553 train rows и valid tokens. Одинаковое affine-преобразование применяется ко всем local tokens; повторённое mean строится после него. Убрано clipping, нарушавшее согласованный affine-контроль. Saved scaler включает fit IDs hash. Внешняя стандартизация является channel-wise train-only; nonlinearities learned head общие для обоих arms и не являются отдельной per-token стандартизацией исходных descriptors.

Счётчик `updates` теперь инкрементируется непосредственно после каждого `opt.step()`, отдельно сверяется с1000; каждые5epochs пишутся progress, actual updates и стадия train-only. Прежняя формула числа updates сама по себе не была доказательством выполненных шагов.

## 4. Все шесть моделей отделены от calibration/scoring

Фиксированы zero/mean/local × seed42/43,40epochs,B64,width256,train1553/cal500/screen1021. Один initial state и фиксированные sample orders на seed; RNG перед каждым arm сбрасывается одинаково, а point branch не вводит случайные операции. Train targets, geometry и positive weights относятся к train.

Сначала завершается обучение всех шести моделей, сохраняются checkpoint и точный CPU reload replay cal+screen predictions. Общие raw NPZ и training metadata сохраняются **до** вызова чтения calibration targets. Все шесть block-calibration recipes и binaries сохраняются **до** чтения screen targets. Затем вычисляются заранее заданные local−mean/local−zero/mean−zero и все11 метрик. Выбора лучшей эпохи, seed, subset или новой калибровки по screen в прочитанном коде нет.

Граница формулировки: `labels()` читает CSV и затем выбирает нужные IDs; «held labels не входят в обучение/калибровку» корректно, а буквальное «байты held-меток ещё не парсились вообще» не следует из этого loader. Старый screen и его feature history остаются development evidence.

## 5. Статус и ограничения заключения

Во время основной проверки `complete.json` и cache SHA pins ещё отсутствовали. Runner корректно прекращает работу до fit при таком состоянии; отдельный cache audit ведёт root. Из этого source review не следует разрешение пропустить cache completion или переименовать preparation в completed training.

Нужен ровно закреплённый шестимодельный контраст. No-promotion при отсутствии выигрыша к обоим основным контролям остаётся прежним; старые сильные/слабые исторические heads не заменяют текущий zero-arm. Новых вариантов архитектуры, HPO, refit или submission этот review не предлагает.

### Финальная проверенная версия до cache pinning

Root исправил строку на **`GELU(local_projection + xyz_projection)`**; непосредственно проверены финальный source и совпадение его SHA с config. Нелинейности nativeglobal и512-residual также сохранены.

- Head SHA256 **3e43604260bd052acdf87ab94fb364c140c2d9df978f6663179299f016d04b79**.
- Runner SHA256 **024a8d9fe42c32389cc851d324049937bc5c7cf75066a9299dc650d6e46c5307**.
- Tests SHA256 **500f4529b548c75ea83be606032106bb81c1bcbee8e4ac963305eb186171df83**.
- Draft config SHA256 **a1f51ca0092f09a11511e15b7ff66666026697257977ed221cfba8ebb633a7ac**; он закономерно изменится после добавления completed-cache hashes.

Фатальных ошибок исполнения и нарушений закреплённого zero/mean/local сравнения в данной финальной версии не найдено. Пять targeted tests запускает root отдельно; рецензент не выдаёт source review за выполненный test run. Добавление проверенных cache hashes при неизменном source/recipe не требует ещё одного согласования или цикла архитектурного review.
