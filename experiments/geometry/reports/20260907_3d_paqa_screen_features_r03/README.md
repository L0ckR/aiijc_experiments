# Frozen 3D-PAQA features r03

Completed all 3074 manifest objects in 598.832 seconds; peak CUDA allocation 449,763,840 bytes. Original pretrained backend and FlashAttention were retained. No labels were read.

`features.npz` contains ordered item_id, embedding float32[3074,512], and scores float32[3074,6]. SHA256: `f953307b68204d5e27fdff97fe078cf463f5a429c2891860508a83f0f00c0231`. All arrays finite; no objects dropped.

Replay is approximate, not bitexact. Prior label-blind cross-process diagnostics established numerical variability; this separate run preregistered absolute tolerances 0.003 for embeddings and 0.001 for scores. Measured first16 maxima were 0.00126362 and 0.000243425. Within-process repeat maximum was 1.90735e-6, below unchanged 1e-5. The model stayed loaded between first16 validation and remaining extraction. Original r01/r02 failures remain preserved.

Six output standard deviations: [0.784711, 0.635309, 0.621484, 0.460988, 0.363052, 0.482592]. Minima/maxima and all provenance hashes are in results.json; individual replay drift/RMS diagnostics in known16_replay.json. These are feature/resource diagnostics, not challenge accuracy measurements. Downstream comparisons must consume this exact cache hash.
