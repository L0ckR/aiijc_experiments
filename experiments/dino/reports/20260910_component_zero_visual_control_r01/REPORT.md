# Zero extra visual tokens: component control

Both seeds order the models **component views > whole-object views > zero extra visual tokens**. This supports retaining the component branch for an incremental test with stronger global features; it does not yet establish a reliable score improvement. Independent completion audit: **PASS**.

| Seed | Zero extra visual tokens | Whole-object control | Own-component views | Part minus zero | Part minus whole |
|---:|---:|---:|---:|---:|---:|
| 42 | 12.401060 | 12.620729 | 12.767018 | +0.365958 | +0.146289 |
| 43 | 12.202698 | 12.314855 | 12.663415 | +0.460717 | +0.348559 |

Conditional paired 95% intervals for part minus zero are [−0.137379, +0.887223] and [−0.133523, +1.092453]. Whole minus zero intervals also cross zero. The two seeds share the same previously used 1,021-object screen and are not independent validation samples.

Only two new CPU fits were run, taking 48.19 seconds; the four existing whole/part fits were retained. Each new model uses the existing architecture and saved initialization, all 40 existing epoch orders, six organizer RGB descriptors, geometry, relations, slot masks and visual-availability masks. Only the nine extra visual vectors are zeroed. Each model takes 1,000 optimizer steps. All 1,521 cal+screen predictions replay exactly from saved weights using the original batch boundaries.

Raw prediction and calibration staging is **per seed**: each seed's predictions/replay precede its own calibration and screen evaluation. The next seed uses a fixed recipe and does not read previous metrics. This is not an all-models-before-any-label execution contract.

Part minus zero splits into quality contribution +0.394071/+0.405976 and defect contribution −0.028113/+0.054741. Raw quality AP is 0.654440/0.680441 for zero and 0.663743/0.674352 for parts, so the ranking change is mixed. These diagnostics do not establish a production gain or isolate a universal part-quality effect.

Next bounded comparison: the same zero/whole/part arms with global frozen DINO+SigLIP features and separate global/part projections. That experiment changes architecture too, so its comparison with these historical DINO-only heads will not isolate the causal effect of SigLIP.

Primary sources: [results](output/results.json), [independent audit](independent_audit/REPORT.md), [configuration](config.json), [experiment card](experiment.json).
