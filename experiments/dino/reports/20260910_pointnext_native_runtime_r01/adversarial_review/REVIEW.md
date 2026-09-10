# PointNeXt: независимый review runtime и следующего контроля

10.09.2026. Прочитаны CPU smoke, точные runtime sources, исследовательский отчёт и ранее проверенный local stem. GPU, процессы, обучение и held-метки рецензент не трогал. Large-DINO продолжает иметь приоритет. Создан только этот файл.

**Решение:** подготовка одного native resource16 оправдана; CPU PASS пока не разрешает называть native inference работоспособным. Исправить определение будущего local/global контроля до classifier fit. Готовность скрипта не означает запуск GPU или успешное извлечение признаков.

## 1. CPU PASS соответствует ограниченному smoke, не full forward

`scripts/probe_pointnext_native_cpu_r02.py:19–32` проверяет Torch2.1.0+cu118, совпадение шести файлов converter, SHA checkpoint и strict96 state keys. Затем вызывает native FPS/radius/scatter на четырёх синтетических точках. Результат `cpu_import_results.json` действительно содержит PASS,4,528,808 параметров и `gpu_initialized=false`; `REPORT.md` честно указывает отсутствие full forward и декларацию converter Torch>=2.5.

Граница доказательства: FPS проверяется по числу возвращённых индексов, radius — по первой размерности edges, scatter — по максимуму (`:31`). Нет ни32-neighbor truncation, ни нескольких объектов, ни реального `model.forward_features`. Это не ошибка результата, пока он назван import/operator smoke. Будущий resource должен вызывать именно закреплённый converter с native extensions; успешный CPU fallback не заменяет такой gate.

## 2. Новизна реальна и узкая

Ранее `src/point_patch_encoder.py:14–31` извлекал384-D patch features только совместимым stem Mamba3D/Point-MAE-типа; `scripts/extract_point_patch.py:29` сворачивал64 patches в mean/max/std. Полный Mamba encoder не применялся. Его положительные matched pretrained−random и pretrained−zero результаты сохраняются в `experiments/geometry/reports/point_patch_triplet/comparison.json`; это не завершённое испытание нынешнего PointNeXt.

Текущий checkpoint использует другой полный иерархический encoder и native radius neighborhoods. В закреплённом runtime `torch_pointcloud/models/pointnext.py:1313–1335` заданы XYZ, channels128/256/512/1024, четыре ratio.5,32neighbors и **encoder_depths=[0,0,0,0]**. Поэтому не нужно приписывать малой версии дополнительные residual blocks большого семейства. Новый вопрос — польза сохранённой локальной вариативности этих признаков после предыдущего pooling, а не «3D encoder вообще ещё не пробовали». ModelNet40 pretraining и1024 surface points не гарантируют наблюдаемость мелких дыр, winding или mesh connectivity.

## 3. Существенный confound предложенного repeat-global контроля

В runtime `pointnext.py:869–879` `forward_features` возвращает признаки **до global_sa**. `forward_head(...,pre_logits=True)` дополнительно выполняет обученный `global_sa`, затем pooling (`:881–884`); global_sa построен с radius1e6 и1024neighbors (`:801–812`). Следовательно, напрямую повторять native global embedding в slots и сравнивать с исходными local nodes — значит менять не только локальность, но и pretrained transformation. Разница размерностей при выборе intermediate stage может дополнительно поменять projection capacity.

**Минимальный исправленный двухarm контроль:** во всех моделях оставить одинаковый native global descriptor и geometry; выбрать один local stage до доступа к меткам. Сохранить одинаковые node positions, batch IDs, masks, число slots и learned projection. В candidate передать реальные features этого stage, в control — один заранее заданный pooled descriptor **того же stage**, повторённый по тем же slots. Так различается локальная вариативность при сохранённом сильном глобальном контексте, без дополнительной сетки архитектур. Этот контраст не доказывает причинный эффект pretraining против random weights и не изолирует только правильность feature–position correspondence; таких утверждений делать не надо.

Дополнительная API-ловушка: `intermediates` записываются **до** каждого downsampling и возвращаются в обратном порядке (`pointnext.py:235–245`). Final features и `intermediates[0]` — разные уровни. Resource должен сохранить фактические shape/position/batch tuples, после чего один уровень фиксируется без score-based выбора.

## 4. Минимальный resource gate без classifier и меток

- Ровно16 заранее выбранных train IDs, pinned1024 XYZ/FPS и нормализация; strict checkpoint и реальные native full/local/global forward. Фиксировать dtype, shape, node count каждого уровня, время и peak memory. Encoder в eval: `pointnext_blocks.py:298–300` передаёт `random_start=self.training`, а BatchNorm также зависит от режима.
- Проверить повтор одного входа с тем же dtype/batch contract и неизменность frozen state/buffers. На простом примере без distance ties проверить FPS/neighborhood контракт; отдельным маленьким примером с >32 neighbors зафиксировать truncation и radius-boundary поведение. Четыре точки из нынешнего smoke это не покрывают.
- Проверить batch isolation на двух объектах: batch IDs корректны, соседей другого объекта нет, single/batched inference сопоставляется в заранее объявленной численной точности. CPU/CUDA tie или truncation differences не скрывать ложным обещанием bit-exact cross-device equivalence; выбрать и закрепить native production behavior. Runtime repeat на одном устройстве проверяется отдельно.

Остановить resource при несовпадении checkpoint/source, ошибке full API, OOM/превышении объявленного3.5GiB, nonfinite outputs, нарушении batch isolation или невоспроизводимых ID/node mappings. Не заменять native kernels reference-реализацией молча и не менять point count для получения PASS. По успешным16 измерить ожидаемый объём/время cache до его полного extraction. Это техническая проверка, никаких AP/F1 по16train или выводов о score она не даёт.

## 5. Условия остановки будущей узкой проверки сигнала

После отдельного resource PASS допустим один fixed frozen-encoder screen: исправленные local/pooled arms × дваseed, единые train-only preprocessing и budget, cal-only recipes, все raw до calibration и binaries до held scoring. Без совместного добавления encoder fine-tuning, augmentation и выбора stage. Primary — полный11-output competition score, отдельно quality/defect F1 и raw quality AP.

Если local не выигрывает matched pooled контроль устойчиво на обоихseed, не расширять эту конкретную local-token recipe на большой dataset и не спасать её выбором seed/метки. Положительные point estimates с CI, включающим ноль, означают кандидата для дальнейшей оценки, а не доказанный большой прирост. Низкий абсолютный score даже при плюсе к слабому pooled control не обосновывает замену сильной модели или submission. Старый frozen-versus-finetuned PointNeXt gate из `reports/single19_pointnext_candidate.md` проверяет другую гипотезу; его пороги и критерии нельзя незаметно выдавать за preregistration нового local-versus-pooled опыта.

Замечания переданы root и автору resource preparation. Они не требуют нового пользовательского approval и не подразумевают разрешение рецензенту запускать GPU.

## Проверка подготовленного GPU resource source

Дополнительно прочитан ещё не запущенный `scripts/probe_pointnext_native_gpu_r01.py`, SHA **961ea808685411adc4d22af639900666d79e5b8e6da457d70694e2141baaa158**, и `20260910_pointnext_native_gpu_resource_r01/config.json`. Исправление основного контроля включено корректно: final pre-global-SA stage сохраняется отдельно, его arithmetic mean повторяется по тем же slots, native global descriptor общий (`:38–48`). Реализованы фактический native full forward, повтор по16train, дополнительные65-point neighborhoods и single/pair сопоставление. Фатального несоответствия API по прочитанным исходникам не обнаружено; GPU совместимость остаётся предметом этого resource.

Конкретные замечания к unexecuted draft, переданные до запуска:

1. `:11–12,77–78` разрешают существующий каталог без results и могут перезаписать failure/частичныеNPZ. Root уже взял исправление на безусловно fresh output с guard до failure writer.
2. `:72` проверяет deadline только после всего выполнения. Root уже предусмотрел внешний timeout300 для реальной границы времени; он должен завершать только этот resource, не соседний DINO.
3. `:58–60`: у65точек максимальное расстояние0.5 при radius1, поэтому ожидается ровно32neighbors на каждый query. Проверка `0<count<=32` недостаточно сильна; заменить на `counts==32`. Если заявляется изучение выбора соседей при truncation, сохранить сами dense edges или их certificate, поскольку одни counts не характеризуют выбор CPU/CUDA.
4. `:61–72`: reset peak после warm encode исключает первоначальный пик из итогового memory report. Сохранить warm peak и сообщить максимум warm/measured. Это уточнение измерения ресурса, не дополнительное обучение.

Эти локальные исправления не меняют гипотезу, weights или выбранный stage. После их внесения оснований откладывать отдельный16train resource из-за ещё одного review нет. Full-cache extraction и classifier fit данным source review не объявлены выполненными или автоматически назначенными.

## Закрытие resource-замечаний: фактический PASS

Реально выполнен исправленный resource; прочитаны его source, command и `20260910_pointnext_native_gpu_resource_r01/output/results.json`. Идентичность:

- Runner SHA256 **331227593fc9acdc301f51dc34b26e30ec33ed8f792eb5cd941ce39a0a5d0e5a**.
- Config SHA256 **8bb89285b33169a720e28d15b3a75eeaab988d4661a9f562845abbab46eb1d4e**.
- Results SHA256 **96bfe1d9ea8c4529f079b84a5302bc8283dafb0d58b5e7d9e7320bd51216711b**.

Все четыре замечания закрыты до запуска: source отклоняет любой непустой output до failure writer (`:11–15`); command содержит отдельный `timeout --signal=TERM --kill-after=15s 300s`; dense65 требует ровно32neighbors и сохраняет edges (`:60–61`); итоговый peak берёт максимум warm и последующих измерений (`:62,73`). Пустой существующий каталог допустим, сохранённые результаты и failure не перезаписываются.

**PASS,56.4832 секунды,16train объектов**, strict96keys, float32 безTF32/autocast. Повторы на одном устройстве точные: maximum raw drift0. Final pre-global-SA stage действительно **64×1024**, native global **1024**, positions64×3. В single/pair проверке максимальная разница **9.536743×10⁻⁶**, в объявленном допуске1e−4. Peak allocated с warm **0.154394GiB**, reserved **0.220703GiB**. Это подтверждает работоспособность выбранного native extraction на16train и измеренный ресурс; оценок classifier или доказательства полезности новых descriptors ещё нет. Полный cache3074 готовится отдельно с фиксированными batch1/float32.

## Один фиксированный head и ровно три контроля

**Исторический ориентир:** настоящий совместный DINO-B336+SigLIP+geometry head уже есть в `experiments/siglip/reports/dinob_siglip_feature_fusion/{manifest,results}.json`: `FrozenViewHead`, width256,8epochs,408геометрических признаков, scores13.717919/13.264310. DINO-Lreg+SigLIP имеет13.573872/13.707418. Ни один не является доказанно лучшим или promoted baseline; их нельзя сравнить причинно с новой40-epoch конфигурацией. Для текущей проверки сохраняем фиксированные DINO-B+SigLIP sources и измеряем собственный zero контроль одновременно с новыми arms.

**Выбранная конструкция — feature residual к `FrozenViewHead(width256)`, без смешивания64 point tokens с6 image tokens в одном attention.** Сохраняются исходные image projection, per-label attention и geometry pathway (`src/frozen_view_head.py:54–89`). У исходного global head последний слой — Linear512→11. PointNeXt добавляет512-D feature residual непосредственно перед этим слоем; image per-label contribution остаётся прежним. Это единый совместно обучаемый11-output classifier на frozen encoders, не метамодель над готовыми предсказаниями.

Отдельная point-ветка: общий local projection1024→128 и XYZ projection3→128, затем нелинейность; по64 tokens фиксированные mean/max/std; native global1024→128; concat384+128→512 и один512-D residual. Ни query-stage search, ни новый transformer не добавляются. Для local и повторённого stage-mean применяется **одна и та же train-only affine normalization**, обученная только на настоящем train-local массиве; не нормализовать каждый токен отдельно так, чтобы у control возникло иное преобразование. Native global использует свой train-only transform. Mean control вычисляется из выбранного final stage, не из global_sa output. Нормализация XYZ/geometry и все source masks общие.

| Arm | Local branch input | Native global / XYZ | Feature residual |
|---|---|---|---|
| zero source | Нули | Нули | Жёстко0 после branch |
| stage mean | Arithmetic mean final-stage features, повторённый64раза | Реальные, одинаковые с local arm | Обучаемый |
| local | Реальные64×1024 final-stage features | Те же global/XYZ | Обучаемый |

Hard-zero обеспечивает важный контроль: **при тех же базовых весах zero arm функционально равен исходному image+geometry `FrozenViewHead`**, а дополнительные пустые slots не разбавляют image attention. Это проверяется прямым сравнением forward с базовым head и изменением point inputs в zero режиме. Не оставлять в residual trainable bias или point-global вклад вне zero gate. Point-ветке не нужен отдельный stochastic dropout: это позволяет сохранить последовательность RNG исходного image path. Все три arms всё равно имеют одну архитектуру и одинаковую инициализацию/порядки внутри seed.

Root зафиксировал **40epochs,B64,width256,seeds42/43**, итого ровно6fits zero/mean/local, без выбора нового положительного label subset. Исторические8epochs упомянуты только как происхождение архитектуры, не как сопоставимый baseline. Все6 raw сохраняются до cal; все6 recipes/binaries — до held scoring. На момент этой записи Terra только готовит и проверяет source; **ни head fit, ни refit ещё не выполнены**. Fit ждёт completed cache и закреплённого протокола, а не нового пользовательского approval.

Основные контрасты local−mean и local−zero отвечают разным вопросам: польза локальной вариативности и добавочная польза полного нового source. Mean−zero описывает вклад pooled PointNeXt вместе с XYZ. Преимущество в этих контрастах не доказывает отдельно причинный эффект pretraining или правильности пространственного correspondence; для этого здесь нет random-weight/shuffled-position arms, и добавлять их в данный пакет не требуется. Малый плюс к mean при проигрыше zero не является основанием для расширения; никаких автоматических full-refit/submission из этого пакета.
