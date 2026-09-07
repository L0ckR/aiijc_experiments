# SigLIP visual LoRA, accumulation64

Завершённый фиксированный screen на1553train/500cal/1021screen, seed42. По сравнению с исходным visual LoRA r01 изменена accumulation4→64: microbatch1,25 вместо389 AdamW updates за один проход, последнее окно17 строк. Остальные веса, rank4, LR1e-4 и warm-head recipe сохранены.

| Arm | Score | Quality F1 | Weighted defect F1 | Raw quality AP |
|---|---:|---:|---:|---:|
| warm | 13.669082225 | 0.701986755 | 0.664921468 | 0.738561057 |
| last4 | 13.400992443 | 0.677740864 | 0.662358381 | 0.738600422 |
| all | 13.451163712 | 0.684385382 | 0.660730989 | 0.738212454 |

Время 793.78 с, complete=true. All27 ниже warm на0.217919; предзаданный gate не пройден, второй seed не запускается. Warm image-path совпал с r01. Cached CPU score13.625639 — отдельная диагностическая ветвь, не baseline для этого GPU сравнения.

[Результаты](results.json), [карточка](experiment.json), [конфигурация](config.json), [команда](command.txt), [provenance](provenance.json). Выборка screen многократно использовалась для разработки; это не независимая оценка LB.
