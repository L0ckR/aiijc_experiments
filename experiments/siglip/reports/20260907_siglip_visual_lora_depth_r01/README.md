# Supervised visual attention LoRA, SigLIP

Парное сравнение завершено за 13.23 мин. Во всех вариантах одинаковые 6 изображений 384px, геометрия, train1553/cal500/screen1021 и начальная голова после 8 фиксированных CPU-эпох. Last4 и all получают одну эпоху head+rank4 LoRA, batch1/accum4, 389 обновлений, LR1e-4. Исходные веса backbone заморожены.

| Arm | Score | Quality F1 | Weighted defect F1 | Raw quality AP |
|---|---:|---:|---:|---:|
| Frozen warm, actual image path | 13.669082 | .701987 | .664921 | .738561 |
| Last4 attention LoRA | 13.547402 | .689655 | .665085 | .734622 |
| All27 attention LoRA | 13.325482 | .673993 | .658556 | .742407 |

All27 хуже warm на .343600 и last4 на .221919. Заранее заданный критерий +.15 к обоим контролям не пройден; seed43 не запускается. Рост raw quality AP сам по себе не компенсировал F1. После выбранной на calibration связи с предсказанными дефектами quality AP составляет .758919/.742059/.748180 для warm/last4/all.

Контроль на cached FP16 features с CPU-головой дал 13.625639. Это отдельная диагностика: он не заменяет image-path baseline 13.669082. Средняя разница вероятностей путей .001174, максимальная .034070.

[Независимый аудит](independent_audit.json) не нашёл утечки, ошибок ID/labels, скрытого unfreeze или нарушения градиентов. All-vs-last4 — сопоставимый тест области адаптации с разной ёмкостью: 746 496 против 110 592 параметров. Warm не получает дополнительную эпоху головы, поэтому прирост к нему нельзя целиком приписывать LoRA; отдельный head-only контроль оформлен соседним run. «Все27» означает attention qkv/proj, не full-parameter fine-tuning MLP/norms/patch embedding.

Источники: [results.json](results.json), `runs[i].metrics`, `ap`, `advance_seed43=false`; [диагностика calibration](quality_calibration_diagnostic.json), [config](config.json), [command](command.txt), [provenance](provenance.json). NPZ, train history и компактные head/adapter checkpoints сохранены. Два resource smoke предшествовали task scores; 4 CPU-теста пройдены. Screen повторно использовался в кампании; это не независимый LB.
