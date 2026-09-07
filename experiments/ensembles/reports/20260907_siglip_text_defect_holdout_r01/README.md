# Fixed text defect experts: extended evaluation

Completed after strict known-data replay gates. Predictions were saved before opening unseen labels; no fitting or recalibration. Quality and untouched binary outputs remain exactly matched controls.

| Expert | Primary fold0 Δ42 / Δ43 | Actual production fold0 Δ42 / Δ43 |
|---|---:|---:|
| set | +0.003059 / +0.006365 | -0.044705 / -0.040013 |
| noisy | -0.023968 / +0.027358 | -0.069190 / -0.064270 |
| partial | +0.003222 / -0.010299 | -0.000348 / -0.007560 |
| union | -0.017688 / +0.023423 | -0.114243 / -0.111843 |

Production baseline score14.389712622909837. Fixedunion loses−.114243/−.111843; conditional95%pairedbootstrap intervals [−.168274,−.062095]/[−.168594,−.061294]. **Do not promote these experts.** Tinyset gains against weaker frozen heads do not transfer to actual production.

Primaryfold0 has3003rows, outside the3074currenthead/selectionmanifest but not pristine acrossprojecthistory. Secondary5890 includes fold0; modelseeds and overlappinggroups are not independent replications. Full per-labelF1/AP/contributions and all1000draw conditionalCIs are in results.json. Productionreference contains binarypredictions, so its AP is not invented.

Source/config unchanged; prediction timestamp 2026-09-07T16:30:47.186829+00:00, evaluation start 2026-09-07T16:30:55.774590+00:00, result timestamp 2026-09-07T16:34:16.811071+00:00. Evaluation elapsedapproximately201.04s from filesystem timestamps. No newCSV or leaderboard upload.
