# Fixed quality experts against stack7

Direct replacement by all six small quality experts is rejected. On the same 5,890 rows, stack7 scores **14.056811**, while every replacement loses score. Ten final defect columns stay exactly unchanged. Independent completion audit: **PASS**.

| Seed | Expert | Score | Delta to stack7 | TP / FP / FN | Conditional 95% interval for delta |
|---:|---|---:|---:|---|---|
| 42 | Uniform | 13.718244 | −0.338568 | 654 / 400 / 247 | [−0.551464, −0.107460] |
| 42 | Good ×2 | 13.495487 | −0.561324 | 542 / 233 / 359 | [−0.823409, −0.316243] |
| 42 | Rare good | 13.687521 | −0.369290 | 648 / 397 / 253 | [−0.595947, −0.136112] |
| 43 | Uniform | 13.711862 | −0.344950 | 637 / 368 / 264 | [−0.567252, −0.114071] |
| 43 | Good ×2 | 13.684241 | −0.372570 | 657 / 416 / 244 | [−0.584962, −0.139060] |
| 43 | Rare good | 13.776475 | −0.280336 | 685 / 444 / 216 | [−0.496711, −0.050001] |

Stack7 quality TP/FP/FN is 640/280/261. Uniform seed42 recovers 14 additional good objects but adds 120 false-good predictions. Improvements previously measured against a weaker DINO control therefore do not establish incremental value for stack7.

No fitting, calibration, weight search or endpoint selection was performed. All six saved predictions and thresholds were evaluated; final splices were persisted before metric calculation. Canonical labels and IDs, all six scores/confusions, defect preservation and the original full 8,964-row stack7 score 14.252818 replay exactly.

The experts trained on 1,553 objects, unlike the original nested producers and meta-model. This is a direct replacement utility check, not a causal comparison of architectures at equal training size. Labels have research history; the paired bootstrap is conditional on fixed predictions. No new submission or leaderboard estimate follows. The separate outer-split quality experiment addresses matched training partitions.

Primary sources: [results](output/results.json), [independent audit](independent_audit/REPORT.md), [configuration](config.json), [experiment card](experiment.json).
