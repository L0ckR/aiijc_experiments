# Dense DINO-B depth GPU resource gate

PASS on RTX4070TiSUPER, production organizer RGB-normal sixviews336px, geometrywidth766, external pretrained revision4685c99dabffe5affac90bd99dbffd25801ae58d. No foreign processes stopped; preflight1371MiBused/14691MiBfree. Only16fixedtrain IDs and their targets entered the loss; no validation/score/fullfit.

| Depth | Trainable total | Peak allocated GiB | Peak reserved GiB | First8-object update sec | Second8-object update sec |
|---|---:|---:|---:|---:|---:|
| 4 | 29327773 | 1.024 | 1.076 | 1.607 | 0.281 |
| 12 | 86043037 | 1.842 | 2.133 | 0.572 | 0.556 |

Both arms use SAMEseed42, identicalfreshrandomheadSHA, sameexternalbackbone, target tensors, classweightedBCE, B2×4 effective8, same nonreentrant gradientcheckpointing. Firstwindow losses are exactlyequal(.7912736386060715), before updates. Blocks4vs12 plus finalnorm/head are trainable; patch/position embeddings stay frozen in both. Explicitprecisioncontract matches production. Savedfulltrain preprocessing was reused solely for production766dim input; no tasktrainedmodelparameters reused. This is a resourcegate, not a match to the40epochwarm state of a future learning experiment. ResourceGradScaler1024 is fixedbotharms versusproduction65536 and is disclosed.

Two optimizer updates succeeded perarm with finite nonzero unclippedglobalgradnorms(last4:5.2154,4.4237;all12:6.0648,5.0777), and checkedheadparameter changes≈5e−5. No update skipped. The finite globalnorm covers every materialized parametergrad; individual perblockgradients were not separately archived. Checkpointconfiguration and trainableparametercounts are saved. Hardcap8GiB passed. The16sample layout has no partial final accumulationwindow;2/8weight permeanmicrobatch is exact for these twofullwindows. A future1553row/fulltrain runner must use explicit sample-weighted remainder math rather than extrapolate a constant divisor.

Secondwindow all12≈.556s versuslast4≈.281s on this tiny warmed in-memory batch. Do NOT claimall12 is faster based on totalfirstarm startup or extrapolate this directly to disk-backed fulltraining. Actualproduction last4full8964 previously cost846s including preprocessing/inference; all12roughly2×compute is plausible but unmeasured. No3epochrun was started.

## Primary pins

- experiments/dino/reports/20260910_dino_dense_depth_resource_r01/config.json: `65a0e0073458ca3566b54d513937d9a9f2234eac0042d3246161628308235e89`
- scripts/probe_dino_dense_depth.py: `c82c893917e488096656be5971c88752e15da5ff0320d632eeba9c75d4dfba8f`
- experiments/dino/reports/20260910_dino_dense_depth_resource_r01/output/results.json: `1caeab00d1242245d2072bf1c5ee0cd064f124ba04dc39eea047c63d28ee3ebf`
