# Qwen3-VL4B frozen semantic features

Full extraction completed in 514.870 seconds; peak9008410112 bytes. Resource smoke passed on the first16 train objects; the full run has passed its exact cached-FP16 known16 replay gate. Labels are never loaded.

Input is the original six-view normal-map contact sheet with the exact Qwen2 task prompt and pixel bounds200704/301056. Qwen3 native merged patches yield294 visual tokens versus384 in Qwen2, so this is not a token-exact architecture comparison. The model is official Qwen/Qwen3-VL-4B-Instruct at ebb281ec70b05090aa6165b016eac8ec08e71b17, BF16 SDPA batch1. Both weight shards passed officialSHA256; the isolated Transformers4.57.3 runtime is separate from all previous environments.

Completed output contract: `data/qwen3vl4b_semantic_screen_r01/features.npy`, float16[3074,3,2560]; `ids.csv` exact train1553/calibration500/screen1021 manifest order; `complete.json` only after completion. Slots are last prompt token, last8 text-token mean, image-token mean at the final language layer. There is no generated reasoning and no PCA. Causal image-token representations cannot see the later task prompt.

Downstream classification/calibration is separately registered. This resource run measures no quality score and establishes no challenge improvement.
