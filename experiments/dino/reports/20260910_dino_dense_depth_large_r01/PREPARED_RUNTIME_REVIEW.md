# Prepared large-DINO runtime review

Still **prepared/unlaunched**, secondary to the user's weighting study. No GPU resource or fit has run. Main source/config remain8b6813ed… /f903edf8…; original completed1553 sources/configs unchanged.

| Check | Evidence / status |
|---|---|
| Split | `train_dino_dense_depth_large.split_ids`: canonical8964 unique IDs, originalfold0=3003, originalcal500, remaining5461, exact union/disjointness; original1553 train subset5461. Actual ID-only CPU check PASS5461/500/3003. |
| Labels | Only requested5461 rows enter numeric training targets; calibration500 requested after all4raw/replay artifacts; held3003 requested after calibration_complete. Important literal nuance: shared `read_fit_labels` parses CSV chunks containing other rows but discards them before target construction. Thus no held targets are used, rather than claiming their bytes are never parsed. |
| Geometry | Freeze original label-blind766column schema; fit cleaner/median/mean/std on5461 only. Existing1553 subset prevents retained nonconstant/distinct columns from becoming constant/duplicate on larger fit. No original fitted scaling values used. Resource also uses this new fit-only preprocessing. |
| Same initialization | One fresh40epoch warm head per seed, reused by strict state load for depth4/depth12. External backbone SHA pinned; RNG reset before construction AND after construction; independent seeded DataLoader per depth. Orders saved each epoch. Seeds differ intentionally; common initialization is within each seed, not across42/43. |
| Depth/forward | Reuses immutable `make_model`; only last4 vsall12+norm trainability changes. Both patch/position embeddings frozen, backbone eval, head train, checkpointing nonreentrant, same mixed-precision descriptor quantization. |
| Updates |5461 gives2731microbatches;683windows/epoch×3=2049updates. Final window sizes2,2,1 weights.4,.4,.2. CPUtest PASS. Zero skipped required; every expected block positivefinite gradient and earliest block actual update verified first window. |
| Raw/checkpoint ordering | All4 checkpoint+orders+3503 raw predictions and independent reload predictions saved before raw_complete, then cal500 recipes, then held metrics. No held epoch selection. Source-order CPUtest PASS. |
| Replay | Rebuild exact external model, reload saved trainable state, require exact trainable-key coverage, all3503 raw maxabs<=1e-6, then exact final binaries after calibration. This is prepared enforcement, not an already passed GPU gate. Frozen model buffers remain unchanged because backbone stays eval. |
| Fixed contrasts | Fullall12 vs4, plus all10defect binary splice with last4 FINAL quality bitexact. No per-label candidate selection. |
| Resource | Same16originaltraining IDs; fresh random head, two updates/depth, not a warmed-head quality test. Peakallocated8GiBcap is process allocation, not a reservation of free GPU. OOM fails; do not stop foreign jobs. |
| Controller | Waits exact component process terminal plus completed encoder artifact; resource must exit0/statuspassed before full. No launch yet. Component dependency PID/start identity must be rechecked before eventual registration if current pipeline changes. |

One concrete draft issue fixed in a NEW resource revision: original unexecuted probe allowed an existing output directory and could replace a failure artifact on repeated execution. `scripts/probe_dino_dense_depth_large_r02.py` now rejects any existing output BEFORE entering failure handler. Original probe/config preserved. Use resource_config_r02.json and pipeline_config_r02.json; full training source/config unchanged. Actual CLI test with a preexisting sentinel directory rejects without creating failure.json or touching sentinel, before data/GPU access.

New probe SHA7e35453dc46dc1bb4903e08a215071f5a7eb350d3a17714a98e954c1bd91a363; resource_config_r02 SHA4eb2f9956d4ac31700ef51b03dbf2516daa26c64b2161637a7931dd4e078884a; pipeline_config_r02 SHA406deba2db5a00cabd20b2f9bb9f22b01609ecc30f73fc6bd9ecf1de56fb192a.

Known limitations: ~1–2h estimated four fits, larger dataset intentionally increases updates; heldfold0 has project history; no clean independent validation or guaranteed gain. GPU resource/replay/score are all still unmeasured for this new split.
