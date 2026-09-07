# Giant matched training: no scaling bug found

The observed SO400M spikes are consistent with a single hard quality-positive example under weighted BCE. `TRAIN loss` is **one object's raw loss**, printed every50objects; it is neither an accumulation-window mean nor an epoch loss.

The two largest recorded losses are4.707341 (seed42,step600) and2.468915 (seed43,step600). Reconstructed seeded DataLoader orders both map to trainindex104, item `13b75df0-8107-47b0-b4b7-cae04766c6f8`, quality1/all10defects0. Localworkers0 and2 have identical orders. This mapping assumes the same PyTorch sampler behavior in cloud; remote per-item IDs were not logged.

Quality has metricweight0.5 and train-fitted positiveweight2.3741846. An isolated quality-positive logit−4 with otherwise confident correct defects produces weighted loss**4.770082** on CPU. Therefore a4.7single-object spike does not imply numerical divergence or an8x accumulation error. Exact attribution remains unproven without that object's logits; do not infer label noise.

CPU float64 verification of all1553samples: accumulation gives194windows×8 plus1tailwindow×1; maximum gradient difference from whole-window BCE **2.22e−16**. There are195optimizer opportunities. Partial window and2step smoke scaling are correct.

Both backbones use the same metricBCE, batch1/accum8, scaler1024, unscale-before-clip5, AdamW and fixed1epoch/horizon3. Autocast applies toencoder, descriptors returnfloat32 forhead/BCE. Last4blocks/finalnorm/attentionpool andhead train; backboneeval does not disablegradients. Existing smoke checks frozenparameterhashes andnonzeroblock/poolupdates. No new mismatch found. Scaler skip/update counters are not logged, so finite loss cannot certify every optimizer opportunity updated weights.

Same-seed minibatch/dropout progression is restored after width-dependent construction; commonhead tensors shareinitialvalues. Architecture-specific inputprojection dimensions intentionally differ. Train1553fold2 only fitshead/backbone andweights; calibration500 selectsoutputthreshold/rule; screen1021 evaluatesfixedfinalcheckpoints. Eightheadwarmepochs plusonefineepoch, no best-ofscreen selection. Archive source c6de2e58… andallpackagemembers verified.

Verdict: **continue the existing matched experiment; no corrective training change justified by these spikes**. Reportfinalcrosscal/AP/CI; never infer benchmark fromtrainloss. Futureversioned logging ofwindowmeans/losscomponents/scalerskips could resolve remaining numericaluncertainty. No remote calls,GPU,producer changes orretraining in this audit.

Evidence: single19_giant_loss_spike_audit.json, single19_giant_loss_synthetic_check.json, single19_giant_loss_observed_rows.json.
