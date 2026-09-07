Qwen2-VL-2B Apache-2.0 feature extraction completed: all 3074 fixed-screen objects, 3 ordered vectors of 1536 dimensions, 700.35 seconds, 5.25 GB peak allocated GPU memory. Four-object smoke repeated exactly. The last prompt token and last eight text-token mean depend on the task definitions; the image-token mean precedes that text under causal attention. No labels were read by the extractor.

[Configuration](full_config.json), [results](results.json), [weight hashes](weights_manifest.json), [CPU head comparisons](../20260907_vlm_semantic_head_screen_r01/README.md).

The identical smoke repetition uses the same batch size. Changing batch2 tobatch8 yields highlysimilar, non-identical features (cosine .99975-.99989, relativeL2 1.48%-2.24% for first4 rows). This numerical limitation is recorded in the independent audit; no cross-batch exactness is claimed.
