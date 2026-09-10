# Quality-only KD addition to Stack7

Fixed .2 all11 quality-side mixture; final ten defect bits unchanged. All9 mixtures and cal-only recipes are frozen before pooledheld scoring. The primary raw mean of seeds42/43 failed.

|Variant|Pooled score|ΔStack7|Conditional95%CI|
|---|---:|---:|---|
|seed42|14.204888|-0.047930|[-0.134152,+0.041661]|
|seed43|14.303962|+0.051144|[-0.018641,+0.118771]|
|mean42_43|14.219565|-0.033254|[-0.120746,+0.048279]|

Baseline14.252818. Primary mean14.219565 fails allfour predeclared candidate criteria. No reinterpretation as a successful mean ensemble.

Seed43, selected after viewing the results, has positive deltas on all3outers: +.153709,+.021928,+.001572; outer1+2 combined +.013173. Quality TP1038→1037, FP467→445, FN334→335. The latter supports an exploratory full refit explicitly requested by the user, with no independent or LB-superiority claim.

[Independent audit](independent_audit/results.json) reproduces all9 mixes, recipes, binaries and manual metric components. Diagnostic fold1 mean raw quality AP .820162→.824188, but learned max-rule alpha.30 reconciliation reduces AP to.798164; this motivated the separately registered direct-threshold follow-up. Held AP is descriptive, not untouched selection evidence.

[New full-refit candidate](../20260910_stack7_kd_quality_refit_seed43_r01/REPORT.md), [primary results](output/results.json).
