# Expanded confirmation: visual→geometry gate не подтверждён по score

Полный исходный fold2:2996train объектов. Взяты точные500calibration IDs из compact, оставшиеся2465fold1 — screen. Manifest `reports/siglip_quality_rank_expanded_control/manifest.json`; nominal512/1536 в старых текстах не равны фактическим iterative-stratified counts, сохранённые IDs authoritative. Expanded screen частично пересекается с compact и не является pristine holdout.

Recipe не менялся: onejointFrozenViewHead, linear768→128 visual gate на geometry, zero initialization с сохранениемRNG; matched same-parameter zero-condition control.8фиксированных эпох, batch64, seeds42/43/44/45, CPU≤2потока. Scaler/cleaner/weights fit толькоtrain, threshold/quality rule толькоcalibration. GPU и исходные общие scripts не использованы/не изменялись.

|Seed|Control score|Visual score|Δscore|Control defect F1|Visual defect F1|Δquality AP|Δweighted defect AP|
|---|---:|---:|---:|---:|---:|---:|---:|
|42|13.578894|13.721631|+0.142738|0.666223|0.668163|+0.003291|+0.000212|
|43|13.979222|13.921627|−0.057595|0.670412|0.673664|+0.001948|+0.000665|
|44|13.751480|13.938001|+0.186520|0.664037|0.669310|+0.003192|+0.001287|
|45|13.873063|13.706467|−0.166596|0.665913|0.660540|+0.001925|+0.001441|

Средняя Δscore **+0.026267**, paired row bootstrap95% **[−0.054790,+0.101427]**, выигрыш2/4seeds. СредняяΔquality F1+0.001354, weighted defect F1+0.001273. Все четыре AP изменения положительны, но малы: quality mean+0.002589, defect APmean+0.000901. Это слабый признак небольшого улучшения ранжирования на этом reused screen, не подтверждённый общий выигрыш/достижение19.

**Не продвигать в GPU/full-refit.** Compactmean+0.140791 сузился до+0.026267 и стал mixed поseeds. Mean scores и AP не дают основания подбирать новый threshold наscreen или менятьhyperparameters постфактум. Не продолжаем расширять sweep этой архитектуры без нового основания.

Training всех8голов126.78s. Тесты исходногоgate:3PASS; независимый reviewer подтвердил model/split/init fairness и отсутствие blocking ошибок. `summary.json` содержит absolute quality/defect AP и F1 каждого варианта; `paired_audit.json` — fixed-threshold bootstrap и per-label deltas. Все probabilities, thresholds, geometryscalers и trainedheadweights сохранены отдельно в `zero/` и `visual/`.
