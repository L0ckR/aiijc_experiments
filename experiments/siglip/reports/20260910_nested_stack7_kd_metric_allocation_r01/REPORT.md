# Fixed metric allocation transferred to strong KD

Six CPU fits completed in 229.422 seconds, original three nested outer partitions and seeds42/43. Original40-epoch KD initialization, orders, teacherT2, raw frozen SigLIP features, own-dev geometry preprocessing and calibration procedure were preserved. The sole treatment gives quality half of each loss reduction and the ten defects half, proportional to own-dev positive support. Both hard BCE and soft KD use the same allocation. Independent completion audit passed: all six full checkpoint predictions and binaries, own-dev allocations, geometry/initialization/orders, calibration, manual F1/AP/counts and paired intervals agree.

|Seed|Original KD pooled score|Allocated KD pooled score|Delta|Quality points delta|Defect points delta|Conditional95%CI|
|---:|---:|---:|---:|---:|---:|---|
|42|13.921632|13.937735|+0.016104|+0.004370|+0.011733|[-0.085486,+0.121173]|
|43|13.865476|13.911531|+0.046055|-0.006289|+0.052345|[-0.065236,+0.153589]|

These are small positive pooled point estimates; both fixed-prediction intervals includezero. Outer0 scores decrease at both seeds, outer1 is mixed, and outer2 increases at both. The same development folds have been used repeatedly; the intervals do not remove experiment-selection history.

|Seed|Raw quality AP original→allocated|Reconciled quality AP original→allocated|Quality TP/FP/FN original→allocated|
|---:|---|---|---|
|42|0.775729→0.780495|0.768669→0.772206|1065/591/307→1009/486/363|
|43|0.777900→0.780644|0.770436→0.760497|1024/525/348→1049/574/323|

Raw quality AP improves in all six outer/seed comparisons. Thresholded quality decisions show different precision/recall trade-offs. Intersection and scale lose raw AP and F1 in both pooled seed comparisons; a positive support-weighted defect score does not mean all defects improve.

Preserve the small positive result and the raw-ranking evidence. Do not select one seed, splice outputs, sweep weights, or promote a submission from this result. This exact weighting interaction differs from the historically negative eight-epoch hard-BCE block-allocation screen; it does not make the general weighting method new or establish a route to19.

Primary source: [results.json](output/results.json), SHA256 `419b4a21733b2e6c3c26a61268603d34fd0085c0db148f0879cc65025f6566e5`. [Registration](fit_registration.json) precedes execution. [Adversarial decision](adversarial_review/OUTCOME.md) retains the observed improvement without escalating it.

[Independent audit](independent_audit/results.json), result SHA256 `bb034bed5b2b1b32f9b6db6d366312daa6ed8f6c4d8b71ec08f6b3433eb2ff8e`; execution exited0. Draft schema issues were fixed before any audit execution.
