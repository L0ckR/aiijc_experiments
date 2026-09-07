# Existing defect evidence — no new measurements

Only previously written result JSONs were read; no new labels, predictions, calibration, fitting or selection were performed for this note. Numbers below are recorded Δlabel-F1 for seeds42/43; **bold means strictly positive in both seeds**, not statistically confirmed or production-proven. All use the repeatedly reused1021screen. The per-label posthoc choice is itself exploratory.

| Defect | Qwen CatBoost10% + strong90% | Text100% | Text25% + strong75% |
|---|---:|---:|---:|
| abstract | -0.00673/+0.00305 | -0.02619/-0.00875 | -0.01628/-0.00560 |
| artifacts | +0.00000/-0.01727 | +0.12528/-0.09024 | +0.03107/-0.00772 |
| intersection | +0.00000/+0.00000 | +0.00000/+0.00000 | +0.00000/+0.00000 |
| lowpoly | -0.00059/-0.00592 | -0.06533/+0.06030 | -0.01690/+0.00985 |
| noisy | **+0.00144/+0.01634** | **+0.00192/+0.01054** | -0.00091/-0.01020 |
| open | -0.00232/+0.00000 | -0.02072/-0.02144 | -0.03774/-0.00303 |
| partial | +0.00000/+0.00000 | **+0.00694/+0.00343** | -0.01593/+0.02487 |
| scale | +0.00000/-0.00455 | +0.03183/-0.01212 | +0.03664/+0.00000 |
| set | **+0.01761/+0.00300** | **+0.01263/+0.00832** | **+0.00627/+0.00602** |
| simple | **+0.00352/+0.02431** | -0.03832/+0.02254 | -0.01310/+0.02156 |

Sources: [Qwen CatBoost per-label records](../20260907_vlm_catboost_expert_complementarity_r01/results.json), [text expert per-label records](../20260907_siglip_text_defect_experts_r01/results.json). Their strong baseline is historical BCE SigLIP13.625639/13.546130. Both keep quality binary fixed. CatBoost is the recorded fixed10% blend, not directreplacement. Text25% set improves AP too (+.001619/+.003167); text100% noisy andpartial have mixed AP signs, so their two-seedF1 positives are not evidence of universallybetterranking. Text100% set also has positiveF1 both but AP falls both; the existing preparedholdout fixesset25%, not a new choice here.

## Other recorded branches

[Qwen semantic MLP experts](../20260907_vlm_semantic_experts_r01/results.json): singles abstract andpartial improve against BOTH its matchedzero and metric-weighted baseline. Recorded total-score increments for abstract: +.025346/+.015055 versuszero and+.037246/+.006306 versusmetricbaseline; partial+.020994/+.028023 and+.011432/+.022255. Set improves only versusmetricbaseline (+.023813/+.016987), but failsseed43versuszero. Simple is reverse: positiveversuszero(+.002900/+.019312), negativeversusmetricbaseline. These are score-unit single-label contributions, **not label-F1**, and comparator13.325875/13.619748 is different fromhistoricalBCE. Do not rank those deltas alongside the table.

[TRELLIS experts](../20260907_trellis_defect_experts_r01/results.json): simple score contribution+.013092/−.042709; scale0/+.000944. Neither is strictlypositivebothseeds. Raw latent and pooled caches survive, but there is no supportedlargeorrobustdefectgain here.

Dense spatial query head: [batch32 audit](/home/lockr/projects/ai_challenge_main_stage/reports/single19_dense_gate/paired_audit.json) total-score+.197458/+.306380; [batch64 confirmation](/home/lockr/projects/ai_challenge_main_stage/reports/single19_dense_gate_batch64/paired_audit.json) +.029723/−.015808. QualityAP improvesboth. Those primary JSONs do not record per-defectF1; assigningindividualdefectwins would require a new metric computation, deliberately notdone. Do not infer robust label experts fromaggregatebatch32gain.

## Availability and extension cost

| Branch | Existing material | What production comparison still needs |
|---|---|---|
| Text100% noisy/partial | Savedheads42/43,unittextvectors,all8964SigLIPcache,g766all8964;known1521headreplayPASS≤5.96e−8 | CPUinference onadditionalIDs and fixedthresholdbinarysplice againstsavedstat10fold0. No oldstronghead needed for100%replacement. NoGPU; minutes anticipated, not measured extensionruntime. |
| Text25%set | Samefeatures/models | Oldstrongrawprobabilities onnewIDs for75%component. This remainsblocked by baselineheadparity untilreconstructedcorrectly. |
| QwenCatBoost noisy/set/simple10% | SavedCBM42/43 in experiments/tabular/models/20260907_vlm_catboost_screen_r01;3074frozenQwenfeaturecache | Needs QwenfeaturesonnewIDs AND90%oldstrongrawprobabilities. Recorded original3074extraction700.35s; linear5890projection~22.4minGPU, plusCPUinference. This is anestimate, not evidence fromnewrun. |
| QwensemanticMLP abstract/partial | Savedsemanticheads and3074featurecache | NewQwenfeatures, exactsavedscaler/headreplay, andfrozencontrol/productiontransfergate. Same~22.4minfeatureextensionestimate; comparewithcorrectmetricbaseline. |
| TRELLIS | Cache3074raw8×16³ andpooled536; extraction141.42speak244MB | Newmeshpreprocessing+latent extraction: linear5890estimate~4.5min, subjectmeshcomplexity; no stableexpertjustifiespriority. |
| Dense8×8 | SigLIPspatial3074×6×64×1152FP16cache2.72GB andsavedheads | New5890spatialcache~5.21GB. Prior3074extraction1414.52s ⇒~45minlinearGPUestimate. Currentdiskaftertextcheckpointisfarlessfree thanprevious7.7GiB; additionaldensecachedoesnotcomfortablyfit. No per-labelconfirmationtojustifythisexpense. |

Allproductioncomparisons remain unmeasured here. The actual savedstat10fold0binaryreference permits label-only splice while preservingquality; originalfold0is outsidecurrentheads'3074training/selectionmanifest, yet not pristine acrossprojecthistory. A two-seedpositive ontheoldscreendoesnotestablishgainagainstthatstrongerproductionblend. Prioritize alreadyplannedfixed text noisy/partial/set checks over newarchitectures, withthebaseline-replayblocker respected.
