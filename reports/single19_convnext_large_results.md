# ConvNeXtLarge: завершён, baseline SigLIP не превзойдён

2026-09-06. Существующий PID389393 завершился, `models_research/convnext_large_fold0/oof_image_fold_0.csv` появился. Новое обучение или inference не запускались; анализ выполнен CPU по сохранённым вероятностям.

Проверено точное совпадение всех8964 уникальных item_id и их folds между `models/folds.csv` и `models_research/convnext_large_fold0/folds.csv`. Конфигурация: `convnext_large.fb_in22k_ft_in1k_384`, image320, один encoder с geometry branch, seed42, fold0,2эпохи. В checkpoint был val_score14.129051 без финального TTA. Сохранённый OOF содержит3003 строки исходного fold0 и TTA лучшего checkpoint согласно `scripts/train.py`.

| Модель | Cross-calibrated | Same-row tuned | Quality F1 | Defects F1 |
|---|---:|---:|---:|---:|
| Metric SigLIP2 | 14.288070 | 14.464500 | 0.725159 | 0.703648 |
| ConvNeXtLarge | 13.968869 | 14.231265 | 0.700624 | 0.696263 |

Delta=-0.319201, парный bootstrap95%[-0.663548,+0.011131]. Интервал включает0, но нет свидетельства улучшения; recipe не продвигать как новый лучший single. Основная потеря — quality. Отдельные классы abstract/partial улучшены, чего недостаточно для общего выигрыша.

Результат пересчитан штатным `compare_single_models.py`, сохранён в `reports/single19_convnext_large_comparison.json`. Пороги и quality rule/alpha кросс-калиброваны внутри fold0. Fold0 уже участвовал в выборе checkpoint и экспериментов, поэтому это development estimate, не независимый holdout и не LB.
