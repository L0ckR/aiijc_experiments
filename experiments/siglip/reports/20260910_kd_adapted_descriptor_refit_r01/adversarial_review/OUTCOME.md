# Adapted-descriptor KD refit: outcome decision

2026-09-10. Independent read-only interpretation of the completed producer, [predeclared review](PREFLIGHT.md), original/current adapted references and the now completed independent audit. No new fitting, inference, calibration or metric recomputation.

**Decision: retain this small positive result and its artifacts; do not prioritize expensive outer-fold GPU replication or a full refit now. Both full-score signs passed the stated necessary gate. That gate was never sufficient for automatic escalation, and this decision does not retroactively invent a numerical materiality cutoff or turn a positive result into a failed experiment.**

1. **The comparison is reproducible and slightly positive on the specified outer0 population.** [Primary results](../output/results.json), `comparisons`, record four completed fits in225.782 seconds with the original KD40 controls reproduced. The [independent audit](../independent_audit/results.json) appeared during this review and actually has `status: passed`, `all_four_full_raw_exact: true`, `all_four_binary_exact: true` and `old_kd_control_exact: true`. Its recomputed contrasts agree with the producer.

   | Seed | Original KD40 | Adapted features + KD40 | Full delta | Quality points | Defect points | Conditional95% interval |
   |---|---:|---:|---:|---:|---:|---|
   | 42 | 13.871080 | 13.936182 | +0.065102 | +0.030821 | +0.034282 | [−0.114827,+0.246514] |
   | 43 | 13.799161 | 13.864462 | +0.065301 | −0.020684 | +0.085985 | [−0.128834,+0.273052] |

   Both defect contributions and full-score point estimates are positive. Both uncertainty intervals include zero and permit losses larger than the measured gain. The seeds share the same3003 held objects; they are not two independent population replications. These conditional intervals also exclude the effect of repeated experiment selection on these development labels.

2. **Preserve the actual ranking improvement without claiming a uniform quality-error improvement.** Raw quality AP rises **0.774194→0.782422** and **0.775099→0.781744**. Reconciled quality AP also rises, **0.766725→0.782297** and **0.775387→0.779481**. However, the quality decision trade-offs differ: seed42 TP/FP/FN changes **336/163/121→323/135/134**, sacrificing good-object recall while reducing false positives; seed43 changes **309/122/148→340/183/117**, recovering good objects but admitting more defective ones. Quality F1 therefore rises for42 and falls for43. No single consistent “rescued good objects” explanation fits both seeds.

   Useful defect detail should remain visible: lowpoly raw AP rises **0.701497→0.712104 /0.702331→0.714521**, and open F1 rises **0.251748→0.302564 /0.246575→0.301449**. Meanwhile abstract, scale and set raw AP fall for both seeds. The positive weighted defect score is not an across-the-board representation improvement and does not justify choosing a favorable label subset after the result.

3. **The fresh head did not consistently rescue the already adapted model.** The earlier [joint adapted endpoints](../../20260910_kd_backbone_continuation_r01/output/results.json), `per_seed.*.last4`, scored **13.885877/13.971398**. The new refit is higher for42 but lower for43. This is only a descriptive comparison: head initialization, optimization history and runtime changed. The valid primary comparison remains original KD40 versus adapted-descriptor KD40. It supports a modest useful representation-plus-learning recipe on this development split; it does not establish that the previous joint head was undertrained or that another head schedule would finish a recovery.

4. **A full8964 adapted cache is not a free independent outer-fold validation set.** Each backbone was supervised on outer0 development IDs before its cache was extracted. Rows held by another outer fold can have been training rows for this backbone. Reassigning those cached rows to outer1/outer2 held evaluation would not preserve the outer-safe learning contract. Honest new outer replication needs independently trained backbones for those outer partitions, followed by the required descriptor extraction and head fits. The current small estimated effect, broad conditional uncertainty, adaptive selection history and this marginal GPU cost do not make that allocation a priority. This is a resource decision under uncertainty, not evidence that further adaptation cannot work.

5. **Close the current recipe without erasing it.** Record it as completed, audited, positive in both full-score point estimates and retained without promotion. Keep the exact artifacts and partial quality/defect observations. Do not select one seed, splice outputs, retune reconciliation, add epochs or silently combine this representation with the separately prepared metric-weight objective. That CPU objective, if executed, should retain its original-KD control and independent fixed protocol. Any future genuinely new representation test also needs its own evidence; this result neither establishes nor rules out such sources. No leaderboard improvement or demonstrated route to the >19 single-model target follows from a roughly0.065-point reused-development gain.

Primary producer SHA256: `27e2bab361b69442fde5d484651e0569b18c350b52b2e1df45077115c7529238`.

No additional audit round, model sweep or user-approval step is requested.
