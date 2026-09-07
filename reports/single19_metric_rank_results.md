# Metric BCE + quality ranking: отклонено на matched screen

2026-09-06. Проверены предыдущие manifests: сочетания metric_loss=true и quality_rank_weight>0 не найдено. Запущены четыре новых frozen-head обучения с одним SigLIP2 encoder, выбранными408 геометрическими признаками, fixed8epochs, seeds42/43. Shared src не менялся. Wrapper `scripts/single19_metric_rank_screen.py` принудительно ограничивает PyTorch/BLAS двумя CPU потоками и исключает CUDA; control и candidate запускались последовательно.

| Seed | Metric BCE control | + ranking0.1 | Delta | Quality AP control | Quality AP ranking |
|---|---:|---:|---:|---:|---:|
| 42 | 13.325875 | 13.106850 | -0.219025 | 0.740251 | 0.741856 |
| 43 | 13.619748 | 13.445787 | -0.173961 | 0.752971 | 0.750676 |

Средняя delta **-0.196493**. Парный bootstrap по1021 screen rows:95%[-0.374409,-0.015903], условно на обученных моделях. Quality mean F1 delta=-0.007132; основная оставшаяся потеря пришлась на дефекты. AP quality не показывает устойчивого улучшения.

Точное совпадение train/calibration/screen IDs проверено для обоих новых запусков и исторического BCE-ranking эксперимента. Пороги и quality rule подбираются только на calibration, эпоха фиксирована заранее. Screen многократно переиспользовался; результат не считается независимым holdout. Старые BCE-ranking screens13.637052/13.742340 также выше нового сочетания; простое сложение двух перспективных objectives оказалось хуже.

**Вывод:** не продвигать комбинацию metric BCE+ranking0.1 в дорогое end-to-end fine-tune. Продолжать отдельное подтверждение metric fine-tune на fold1, уже запущенное основным агентом. Результат ограничен указанным весом0.1 и8эпохами; не доказывает невозможность любого другого сочетания.

Артефакты: `reports/single19_metric_rank_control/`, `reports/single19_metric_rank01/`, `reports/single19_metric_rank_comparison.json`, `reports/single19_metric_rank_diagnostics.json`. Новые scores не смешивались с fold0 best14.288070, поскольку протоколы и объём train различаются.
