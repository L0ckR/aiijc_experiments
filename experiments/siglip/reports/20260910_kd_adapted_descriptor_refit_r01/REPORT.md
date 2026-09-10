# Adapted SigLIP descriptors with a fresh original-KD head

Completed and independently audited, outer0 dev3976/cal1985/held3003. The four CPU fits took225.782s. Both unadapted controls exactly reproduce originalKD raw and binary outputs; allfour full checkpoint replays, calibration, metrics and paired intervals passed. This is one frozen visual encoder and one joint geometry-conditioned head at inference.

|Seed|OriginalKD40|Adapted features+KD40|Δscore|Δquality points|Δdefect points|Conditional95%CI|
|---:|---:|---:|---:|---:|---:|---|
|42|13.871080|13.936182|+0.065102|+0.030821|+0.034282|[-0.114827,+0.246514]|
|43|13.799161|13.864462|+0.065301|-0.020684|+0.085985|[-0.128834,+0.273052]|

Keep the small positive full-score and defect-block point estimates. Both intervals includezero, and both seeds evaluate the same reused3003rows. Quality decision trade-offs differ between seeds.

|Seed|Raw quality AP original→adapted|Reconciled quality AP original→adapted|Quality TP/FP/FN original→adapted|
|---:|---|---|---|
|42|0.774194→0.782422|0.766725→0.782297|336/163/121→323/135/134|
|43|0.775099→0.781744|0.775387→0.779481|309/122/148→340/183/117|

Each adapted encoder was supervised on outer0dev. Its full8964cache must not be reused as an independent outer1/2 test: that would move backbone training rows into held evaluation. New outer replication requires separately fitted backbones. No expensive escalation, extra schedule search, seedselection, outputsplice, fullrefit or newsubmission follows from this result. Artifacts are retained; the positive result is not recategorized as a failed experiment.

Sources: [primary results](output/results.json), [independent audit](independent_audit/results.json), [adversarial outcome](adversarial_review/OUTCOME.md). Producer results SHA 27e2bab361b69442fde5d484651e0569b18c350b52b2e1df45077115c7529238; audit results SHA 69e7d276b7cf2272ccb065c8217dbaafdc4f1d50349b584aeaefef11b7fd2685.
