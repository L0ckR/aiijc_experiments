# Qwen3-VL4B resource preparation

Choose official Qwen3-VL-4B-Instruct, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`. Two BF16 shards: 4,967,229,296 + 3,908,490,048 = 8,875,719,344 bytes (8.27 GiB). Download directly to the configured Windows-host cache, avoiding a duplicate HF blob cache. /mnt/c has 166 GiB free; /dev/shm has 30 GiB free but is volatile. RAM available is 57 GiB. No experiment cleanup is necessary. Root cgroup has no memory.max exposed; /proc/self/cgroup is /init.scope.

Official architecture: 36 language layers, hidden2560, 24-layer vision encoder; multi-level DeepStack and interleaved MRoPE are material differences from Qwen2-VL2B. Use SDPA, BF16, batch1, no KV cache, model backbone output only. Estimated model8.27GiB plus1–2GiB activations is plausible within11.64GiB currently free GPU memory; only the 16-training-object smoke establishes feasibility. Full3074 extraction ~47.2MB features and <=2700s gate based on measured steady throughput. It remains frozen prefill: no generated chain of thought, and causal image tokens cannot see the later task prompt.

Same label-free prompt and original contact-sheet image source as the existing Qwen2 extractor, same pixel bounds200704/301056. Native merged patch size changes28→32, so token count must be recorded and comparison is not token-exact. Same three readouts, hidden1536→2560. Training/calibration/screen IDs and CPU downstream recipe remain fixed in any later separately registered screen.

Existing isolated Transformers4.51.3 lacks Qwen3VL. Prepare separate /tmp runtime pinned Transformers4.57.3 (no base/old runtime changes); CPU import/config gate before GPU. No automatic quantization or offload fallback: stop if OOM, report actual resources, preregister another resource variant if needed.

Qwen3.5-4B also exists officially at851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a, 9,319,828,096 shard bytes; hybrid linear/full attention introduces another runtime dependency and model change. Prefer the simpler mature Qwen3VL integration for this bounded test. No evidence yet either model improves challenge score.

Primary sources: [official pinned model](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17), [Transformers Qwen3VL documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_vl), [technical report](https://arxiv.org/abs/2511.21631), [official Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B).
