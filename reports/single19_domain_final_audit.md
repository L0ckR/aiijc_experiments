# Завершённый domain learning-signal эксперимент

Полный четырёхстадийный pipeline завершился exit0. Рецепт отвергнут:
masked normal reconstruction ухудшила обе F1-компоненты и quality AP
на обоих заранее заданных seeds. GPU/job этого эксперимента завершён;
дополнительный supervised-only control не запущен по решению родителя.

|Seed|Original DINO-B224|Adapted DINO-B224|Delta|Quality AP original→adapted|
|---|---:|---:|---:|---|
|42|13.309287|11.650489|-1.658798|0.722667→0.582376|
|43|12.858797|11.575606|-1.283191|0.705864→0.574302|

Средний delta **-1.470995**. Это не калибровочная мелочь:
quality AP падает примерно на0.13–0.14, а оба F1 уменьшаются.

Протокол:512 объектов исключительно learningfold2, source DINO-B
revision4685c99dabffe5affac90bd99dbffd25801ae58d, raw full-frame224normals,
trainable patch_embed+first2blocks, последующие блоки frozen с непрерванным
gradient и checkpointing. Mask заменял patch embedding доpositions/attention.
Angularloss только maskedforeground interiors плюс0.1maskedforegroundBCE.
Seed42,1000fixedsteps, batch2, LRbackbone1e-5/decoder1e-4, AdamW.
Подмножество выбиралось multilabel-stratified, поэтому sampling label-aware,
но objective не использовал class labels.

Обучение1000steps завершено за176.17s; allocatedpeak
610078720B (0.568GiB), hardcap3.5GiB. Patch projection обновилась
max0.00074247, firstblockmax0.00080307;
frozenlastblock побитно неизменен. Реконструкция стала оптимизироваться,
но это не означало обучение признакам качества. Вероятное объяснение —
низкоуровневая перестройка под несвязанный objective нарушила полезные
предобученные признаки; это интерпретация, а не доказанный механизм.

ОБА downstream cache извлечены заново при224, FP32weights/autocastFP16,
float16storage, identical3074IDs и preprocessing. Original336cache не
использовался как контроль. Extraction original657.33s,
adapted554.68s. Каждый encoder получил свежий идентичный
FrozenViewHead,8fixedepochs, seeds42/43; train-onlygeometryscalers,
calibration-onlythresholds. Source/fixedsplit metadata проверены кодом.
Исторический reusedscreen остаётся developmenttest, не независимым LB.

6syntheticCPUtests и реальные CPU/GPUsmokes прошли. Результаты не требуют
нового обучения для воспроизведения score: gateNPZ сохраняет probabilities,
truth,IDs,thresholds,alpha/rule. Основные файлы:

- reports/single19_domain_gate/results.json и paired_audit.json
- models_research/single19_domain_masked/backbone.pt
- data/single19_domain_original224 и data/single19_domain_masked224
- reports/single19_domain_gate_preparation.md (детальный протокол/команды)

Не продолжать этот recipe уменьшением/увеличением сотен гиперпараметров.
Отрицательный вывод относится к этому1000step early-layer masked objective;
он не доказывает невозможность всего domain adaptation. Цель>19 не достигнута.
