# Аудит отдельных моделей и цели >19 — 2026-09-06

AGENTS.md прочитан. Аудит использует сохранённые вероятности и исходный код; GPU не запускался. Источник результатов LB — пользовательские значения в `reports/leaderboard_results.json`, не самостоятельный доступ к платформе. SHA-256 всех пяти указанных CSV проверены и совпадают.

## Реальная метрика и расстояние до цели

`src/metrics.py:competition_score` считает ровно `10 * F1(quality) + 10 * F1(defects, average="weighted")`, где quality — последняя из 11 меток. Максимум действительно 20. Поддержка классов участвует только во взвешивании десяти дефектов. Расхождение 14 и 19 не вызвано забытым коэффициентом: текущие составляющие около 0.72 и 0.70.

Лучший найденный завершённый single — SigLIP2 SO400M384 с геометрическими признаками и metric-weighted BCE, последние четыре блока дообучены. Это один encoder/head, не ансамбль вероятностей. Проверяемые результаты:

| Модель | Cross-calibrated fold0 | Пороги на тех же строках |
|---|---:|---:|
| SigLIP2 metric fine-tune | **14.288070** | 14.464500 |
| SigLIP2 BCE fine-tune | 14.163815 | 14.382990 |
| CLIP shaded12 fine-tune | 14.159691 | см. comparison |
| DINOv2 fine-tune | 14.081487 | см. comparison |

Источники — `reports/*comparison.json`; лучший артефакт `models_siglip2_metric_finetune_v1/oof_image_fold_0.csv`. Повторный CPU пересчёт записан в `reports/single19_metric_recomputed.json`. Для metric модели quality F1=0.725159, weighted defects F1=0.703648. До 19 остаётся 4.711930 балла. Даже идеальный quality при неизменных дефектах даст 17.036484; идеальные дефекты при текущем quality — 17.251586. Поэтому одной калибровки quality недостаточно. Для >19 обе составляющие должны превышать 0.9, а их сумма — 1.9.

Metric против BCE: +0.124255; парный bootstrap 95% [-0.101814, +0.357532]. Эффект перспективный, но не подтверждён как устойчивый. История checkpoint показывает максимум same-row score на epoch2; epoch3 ниже. В имеющихся завершённых сравнениях отдельных моделей результата >19 нет.

## Честность локальной оценки

- `compare_single_models.py` требует точного множества исходных 3003 validation IDs; `load_predictions` отвергает дубликаты, отсутствующие ID, NaN и вероятности вне [0,1].
- Внутри fold0 пороги и quality rule/alpha подбираются на 2/3 validation и применяются к оставшейся трети; всего три части со stratification seed2026. Это устраняет непосредственное использование строк оценки для подбора порогов.
- Encoder/head обучаются на остальных исходных folds, но checkpoint epoch, архитектуры, признаки и многие гиперпараметры уже многократно выбирались по fold0. Cross-calibration **не устраняет** этот selection bias. Эти 3003 строки — development, не новый независимый тест.
- `finetune_dinov2.py` восстанавливает fold из исходного head, исключает этот fold из обучения и использует сохранённую нормализацию head. Metric label weights рассчитаны по train labels. На просмотренном пути прямого обучения на validation labels не обнаружено; полная независимость происхождения всех ранних feature selections этим аудитом не доказывается.
- Название `metric` означает weighted BCE proxy: половина веса quality, половина support-weighted defects. Это не точная оптимизация F1. Модель всё ещё использует sqrt-positive BCE weights.
- Full refit на 8964 объектах не создаёт локального тестового score: test labels отсутствуют. Его оценка переносится из fold-trained прототипа и дополнительно проверяется LB.

## Фактические расхождения LB

| CSV / рецепт | Локальный протокол | Local | LB | Local − LB |
|---|---|---:|---:|---:|
| Stat CatBoost full | Cross-calibrated OOF | 12.683681 | 12.030957 | +0.652723 |
| submissions_fine | Same-row tuned OOF | 14.129230 | 14.123550 | +0.005680 |
| Colab final ensemble | Same-row tuned OOF | 14.535635 | 14.447325 | +0.088310 |
| Latest full-refit SigLIP single | Prototype cross-calibrated fold0 | 14.163815 | 13.943729 | +0.220085 |
| Latest full-refit SigLIP+DINO blend | Prototype cross-calibrated fold0 | 14.321492 | 14.577610 | -0.256118 |

Для latest blend same-row score14.601127 даёт gap+0.023517. Для single same-row14.382990 gap+0.439260. Эти строки используют разные training/calibration protocols и потому не являются оценкой общего фиксированного смещения. Падение около0.65 подтверждено для CatBoost, но не для всех neural моделей. Пользовательскую цель >19 это не меняет. README устарел относительно нового single и уже полученных LB результатов.

## Приоритет экспериментов

Самое обоснованное ближайшее направление — один SigLIP2 с метрико-ориентированным обучением, особенно quality, плюс подтверждение на дополнительных исходных folds. У quality половина итогового веса; поддерживаемый `quality_ranking_loss` уже дал положительный средний эффект на нескольких frozen-head screens (`reports/siglip_quality_ranking_audit.md`). Можно независимо проверять комбинацию metric-weighted BCE + quality ranking и objective/positive-weight ablation, фиксируя candidate recipe до оценки другого fold. Такой head остаётся отдельной моделью.

Не следует ожидать +4.7 от найденного +0.12 эффекта. Для большого скачка нужны новые информативные признаки/предобучение либо исправление систематической причины ошибок. При прочих равных сначала quality и частые noisy/simple/lowpoly: их вклад в баллы намного выше, чем у редких intersection/scale. Полное устранение intersection и scale вместе даёт менее четверти балла по существующему error audit. Расширение sweep только вокруг этих двух редких дефектов цель19 не приблизит существенно.

Фиксировать в каждом новом результате отдельно: single architecture, split IDs, checkpoint epoch, cross-calibrated score, same-row score и наличие/отсутствие LB. Нельзя выдавать train score, максимум по постоянно переиспользуемому fold или перенормированный score за достижение >19 на локальном тесте.

## Диагностика ранжирования и новые запуски

В `reports/single19_ranking_diagnostics.json` сохранены ROC-AUC и average precision напрямую из вероятностей лучшего metric checkpoint, без подбора новых порогов. Quality ROC-AUC=0.955039, AP=0.792730 при распространённости около15%. Высокий ROC-AUC не означает F1 около0.95: AP и фактический cross-calibrated F1=0.725159 показывают, что ошибки ранжирования остаются существенными. Лучший уже сохранённый same-row quality F1=0.734177 в выбранной рецептуре тоже далёк от0.9. Разница общего same-row/cross-calibrated score всего0.176430. Это не доказывает абсолютный потолок модели, но не поддерживает гипотезу, что текущие4.71 недостающих балла спрятаны в порогах.

По сообщению основного агента запущено подтверждение metric SigLIP на fold1 из `models_siglip2_bce_fold1_v1/fold_1.pt`, три эпохи, output `models_research/single19_siglip_metric_fold1`. **Pending, результата пока нет.** Параллельный ConvNeXtLarge имеет текущий checkpoint validation score14.12905; это не завершённый cross-calibrated результат и не основание обновлять таблицу лидеров.

Следующий ограниченный эксперимент: matched frozen-head SigLIP metric BCE с quality ranking weight0.1 против weight0, одинаковые train/calibration/evaluation IDs и два заранее заданных seed; сравнить quality AP и cross-calibrated score, затем продвигать только подтвердившийся objective в end-to-end. Это дешёвый независимый кандидат для параллельного запуска во время fold1 fine-tune; не нужно ждать весь fine-tune для его начала. Для microbatch1 нельзя просто добавить pairwise ranking внутри каждого microbatch: он будет вырожденным. В fine-tune нужна накопленная группа логитов/графов либо иной вычислительно корректный способ сформировать пары; обычная gradient accumulation сама пары не создаёт.
