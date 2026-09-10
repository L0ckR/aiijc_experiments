# Direct quality threshold follow-up

Fixed .2 mixtures reused without changing source probabilities; all three outers calibrate their thresholds on their own cal. Primary is raw mean42/43 quality. Secondary original-rule controls freeze Stack7 alpha/rule before threshold recalibration. This follow-up was informed by the preceding held diagnostic, so reuse is explicit.

|Variant|Pooled score|ΔStack7|
|---|---:|---:|
|stack_direct|14.242592|-0.010226|
|seed42_direct|14.274684|+0.021866|
|seed42_baseline_rule|14.277284|+0.024466|
|seed43_direct|14.290013|+0.037195|
|seed43_baseline_rule|14.294293|+0.041475|
|mean42_43_direct|14.252707|-0.000111|
|mean42_43_baseline_rule|14.284577|+0.031759|

Primary mean is essentially flat (−.000111) and fails its criterion. The fixed original-rule mean +.031759 and both direct individual seeds +.021866/+.037195 are retained as positive point estimates, with intervals includingzero. No secondary control was selected to replace the already registered KD43 refit recipe.

Root independently recomputed all8 pooled scores from confusion counts: [check](ROOT_METRIC_CHECK.json). Raw arrays, calrecipes and binaries are preserved; [results](output/results.json).
