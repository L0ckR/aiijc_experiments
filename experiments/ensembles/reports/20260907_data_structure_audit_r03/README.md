# Исправленный анализ структуры данных

Полные выводы: [ANALYSIS.md](../../../../ANALYSIS.md).

Raw-feature train/test OOF ROC AUC0.496757, conditional95%CI[0.474082,0.517303]. 8964train/669test,808features. Truequality iff no defects:0contradictions. Fold0 exact3003IDs/457good. Single lowpoly/simple группы дают67/136 и88/192 quality FP. Correct lift uses P(A,B)/(P(A)P(B)); raw probabilities are not accepted as binary. Предыдущие r01/r02 invalid и не используются.

[Результаты](results.json), [карточка](experiment.json). Source hashes, all raw feature quantiles/missingness, calibrated baseline error groups and domain folds сохранены.
