# Следующий ограниченный эксперимент: дообучить существующий SigLIP attention pool

**Не запущен.** Предлагается один дополнительный обучаемый модуль в уже сильной
отдельной SigLIP metric модели, без нового backbone, encoder input, decoder,
аугментации или loss. Он следует после отрицательных dense/domain проверок.

В `src/dino_stat_net.py` размораживаются только выбранные transformer blocks
и backbone.norm. У SigLIP descriptor первая1152Dполовина получается через
`forward_head` и pretrained `attn_pool`, который остаётся frozen; вторая —
mean patches. Даже предыдущийall27block experiment оставлял этот pool frozen.
Read-only meta-device inspection текущего timm подтвердил `AttentionPoolLatent`,
**15,238,352параметра**, global_pool='map'. Веса не скачивались, GPU не запускался.
Поиск имеющихся scripts/reports не выявил проверенного unfreeze-attn_pool gate.

Почему это лучше обосновано, чем повтор предыдущих веток: densedecoder после
frozenencoder не дал устойчивого scoregain приbatch64; реконструкция normals
с изменениемpatch_embed/earlyblocks обрушила downstreamAP/F1. Здесь сохраняем
полезные ранние pretrainedfeatures и существующую pretrainedaggregation,
а внимание учится непосредственно по задаче quality/defects. Холодного нового
pool/head нет; глобальный descriptor и обучаемый head остаются прежними.
Это гипотеза небольшого/умеренного улучшения, не обещание скачка14→19.

## Заранее фиксированный gate

- Single SigLIP2 SO400M384, тот же frozen-head warmstart
  `models_siglip2_bce_fold1_v1/fold_1.pt`, seed42, last4blocks, metricBCE,
  LRbackbone1e-5/head5e-5, batch1/accum8, gradscale1024, workers2,
  **ровно1эпоха**, noflip. Epoch1control был частью3epochrun, но scheduler
  шагает только после эпохи: его первый trainingepoch использует тот же LR.
- Единственное отличие от соответствующего уже сохранённого metricfold1
  epoch1 control: `backbone.attn_pool.requires_grad_(True)` и включение этих
  параметров в прежнюю backboneoptimizergroup. Остальные ранние блоки и
  patch embedding frozen. Ни quality-ranking, ни normalflip не добавлять
  в тот же gate: их отдельные процессы уже обеспечивают собственную проверку.
- Перед запуском проверить immutable контроль, его exactsource/config/seed/epoch
  по `reports/single19_bce_fold1_epoch1/README.md`. Если другой настройке не
  соответствует — matchedcontrol нужно воспроизвести, а не сравнивать разные
  источники/число шагов. Эталон metricepoch1 cross-calibrated≈14.232869,
  а не слабый frozen/новыйrandomhead baseline.
- Сначала2realstep gradient/memory smoke: ненулевой gradient/update в latentquery,
  q/kv/proj и отсутствие изменений frozenpatch_embed; обычный GPUmemorycap.
  Ожидаемый прирост optimizer+grad памяти минимум~183MB, с activationreserve
  ориентир0.2–0.6GiB сверх исходного last4blockrun. Требуется измерение.
- Фиксированную epoch1 оценить существующей cross-calibration схемой на тех же
  fold1IDs; сохранить qualityAP/обаF1 и pairedbootstrap. Promotion только если
  растёт score и qualityAP, после чего другаяfoldконфигурация; не выбирать
  удачный checkpoint из нового sweep. Нейтральный/отрицательный результат — стоп.

Время — одна существующая SigLIPfine-tune epoch плюс дешёвая evaluation,
ориентировочно15–40min на свободной подходящей GPU, больше при конкуренции;
это оценка, не новый benchmark. Ни supervised-thirdarm domain, ни expanded
spatial extraction для этого предложения не нужны. Код/запуск ещё не сделаны.
