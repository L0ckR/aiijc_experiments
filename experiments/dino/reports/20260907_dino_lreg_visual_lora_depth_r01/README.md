# DINO-L register visual LoRA

Локальный запуск завершён примерно за 9.8 мин. Backbone `vit_large_patch14_reg4_dinov2.lvd142m`, 24 блока, input336, ImageNet normalization. Descriptor: CLS+mean patch с исключением CLS и четырёх register tokens из среднего. Использованы исходные шесть изображений и та же геометрия, train1553/cal500/screen1021.

| Arm | Score | Quality F1 | Weighted defect F1 | Raw quality AP |
|---|---:|---:|---:|---:|
| Frozen warm image path | 13.321819 | .677966 | .654216 | .730113 |
| Last4 attention LoRA | 12.615855 | .610526 | .651059 | .689190 |
| All24 attention LoRA | 12.732949 | .620209 | .653086 | .690920 |

All24 ниже warm на .588870 и выше last4 на .117094. Критерий продвижения не пройден; seed43 не запускается. Это отрицательный результат данного рецепта на повторно используемом screen, а не всех способов адаптации DINO.

Обе обучаемые ветви начинают с одной train-only головы после 8 фиксированных CPU-эпох и получают дополнительную эпоху head+rank4 attention LoRA: LR1e-4, batch1/accum4, 389 обновлений. All-vs-last4 сравнивает область адаптации и разную ёмкость; warm дополнительно отличается отсутствием новой эпохи головы. Исходные backbone weights, MLP, norms и patch embedding заморожены. Пороги и quality blend выбираются только на cal500.

Resource smoke16train без held score завершён за11.31с: all24 около .16943с/объект, peak1.80GB. Две попытки обычной Colab T4 вернули HTTP503 и контрольные запросы показали0VM. Удалённого обучения не было; причина квоты не установлена. Подготовленный transport bundle хранится локально и исключён из Git, поскольку дублирует обучающие входы; staging code и manifest сохранены.

Источники: [results.json](results.json), `runs[i].metrics`, `advance_seed43=false`; [config](config.json), [command](command.txt), [provenance](provenance.json), [второй Colab ответ](availability_attempt2.json). Четыре CPU-теста проверяют prefix exclusion, parity и градиенты ранних адаптеров. NPZ и компактные checkpoints сохранены.
