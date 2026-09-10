# Input contract for matched SigLIP KD continuation

## Frozen reference being continued

The reference student is `src.frozen_view_head_v2.FrozenViewHeadV2(2304, geometry_dim, targets=11, width=256)` from `src/frozen_view_head_v2.py` and `src/frozen_view_head.py`. Its visual input is exactly six ordered 2304-dimensional descriptors. The completed nested KD experiment reads `data/siglip2_so400m384/train.npy` as `float16`, selects rows by `train_ids.csv`, then casts to `float32`; it applies **no descriptor L2 normalization**. The continuation must load the selected old student `model` state strictly and preserve its dev-fitted geometry `columns`, `dropped`, `median`, `mean`, `std`, clipping to `[-10, 10]`, and ID hashes. It must not refit geometry or silently substitute another head.

Pinned reference artifacts:

- cache array: `data/siglip2_so400m384/train.npy`, SHA-256 `bfa0bd32839e61825980ad4c794e043f04cba4f4eab09dd36f36ecbb5f4daf4e`, shape `8964 × 6 × 2304`, dtype `float16`;
- cache IDs: `data/siglip2_so400m384/train_ids.csv`, SHA-256 `3b64d4eb4c988278c1a7be7ac4b957fadd23d283b64a63487a3bd564005f07e7`;
- cache config: `data/siglip2_so400m384/config.json`, SHA-256 `623d206bbfb4c02c2cd54e69713b5eff065a32530adb5050c8b07d2077dc9647`;
- original 12-fit KD results: `experiments/siglip/reports/20260910_nested_stack7_distill_r01/output/results.json`, SHA-256 `70f9598d3fb957ff7e2a4b4b64a096c898354d238e8b27dd15a090f1ff73739d`.

## Exact image-to-descriptor path

Use backbone `vit_so400m_patch16_siglip_384.v2_webli`, `num_classes=0`, `img_size=384`, in evaluation mode before any optimization. The locally installed runtime is timm `1.0.29` and PyTorch `2.14.0+cu130`. The local Hugging Face ref resolves to revision `5269a45a3c4b03a8efae511eac9bcacdf4bf55e9`; `refs/main` has SHA-256 `9114eebdff9cf849b6478007728067e33862b691588517a4da9d6f69e5a78aed`. The present `model.safetensors` is available locally at that snapshot, size 1,713,059,536 bytes, SHA-256 `542bac8ad54c1effc887315d3d6448fed01a26c900064bc47f342ed5e3e5fb62`. Pin both the revision string and weight-file digest in the experiment configuration and run offline. The project records the weight license as Apache-2.0 in `src/pretrained_policy.py` and `reports/pretrained_licenses.md`.

For every organizer image, preserve the `src.data.split_six_views` order. It chooses the closest layout among `(3,2), (2,3), (6,1), (1,6)` and crops row-major using rounded cell boundaries. Each RGB view uses `ToImage`, resize to `384 × 384` with bicubic interpolation and antialiasing, `ToDtype(float32, scale=True)`, then normalization with mean `(0.5, 0.5, 0.5)` and standard deviation `(0.5, 0.5, 0.5)`. There is no center/foreground crop, normal shading, reflection, or augmentation in the reference cache.

Process one object per loader batch and all six views together. Flatten `[object, view]`, call `backbone.forward_features`, and use `prefix = backbone.num_prefix_tokens`. For this no-CLS SigLIP tower, compute the first 1152 values with `backbone.forward_head(tokens, pre_logits=True)` and the second 1152 as `tokens[:, prefix:].mean(1)`. Concatenate in that order, cast the complete 2304-vector to `float16`, cast back to `float32`, and reshape to `[object, 6, 2304]` before calling the old head. The explicit float16 round trip is part of the reference interface, including when backbone activations or parameters are trained in another precision.

The generic historical extractor implementing this path is `scripts/extract_dinov2_views.py` (`view_descriptor`, `encode_view_chunks`, and its transform). The live model equivalent is `src/dino_stat_net.py`, whose forward concatenates pretrained pooling and patch mean and then performs the float16-to-float32 round trip. The original cache config predates the repository's revision field and does not itself prove the weight revision; the continuation must supply the revision and safetensors digest explicitly rather than infer them from that config.

## Equivalence and training gates

Live CUDA inference is not expected to be bit-identical to a historical float16 cache merely because both outputs are quantized to float16. Autocast, attention kernels, timm/PyTorch versions, image decoding, and resize implementation can change a value across a float16 rounding boundary. Before fitting, save a label-free, fixed-ID replay artifact containing cached descriptors, live descriptors after the required float16 round trip, per-row maximum absolute error, global maximum/mean absolute error, cosine similarity, IDs, image hashes, runtime versions, backend precision flags, revision, and weight digest. Use a predeclared numerical acceptance bound justified by the observed probe; do not change it after reading model outcomes. A failed parity gate means the experiment is a related live-input continuation rather than a matched continuation.

The comparison should keep, for every outer/seed pair, the same dev/cal/held IDs, Stack7 temperature-2 teacher tensor and row order, initial head state, fixed epoch orders, positive weights, hard/KD loss, geometry state, calibration method, and evaluation code. Load the complete old head state before optimizer construction. Record which backbone parameters are trainable and prove every remaining backbone parameter is frozen. If only final blocks, norm, or attention pool are intended to move, assert the exact parameter-name set and save initial hashes. Do not claim identical scalar trajectory: switching from cached descriptors to a live trainable encoder necessarily changes the computation graph and can introduce accepted numerical differences.

Required pre-held staging remains: save all raw predictions and reload checks before calibration labels, then all fitted recipes and binary predictions before held labels. Report the cached frozen-student replay as a fixed control alongside the live initialized model. Separate (a) cache-versus-live initialization drift, measured before updates, from (b) the trained continuation delta. This prevents numerical descriptor drift from being credited to backbone learning.

## Minimal blocking checks

1. Exact six-view IDs/order, preprocessing, descriptor concatenation order, float16 round trip, geometry state, teacher rows, and old head state.
2. Offline revision `5269a45...` plus exact local safetensors SHA-256; no implicit `main` download or unpinned model resolution.
3. Label-free live-versus-cache initialization replay with a frozen, predeclared tolerance and separate reporting of any residual drift.
4. Exact trainable backbone parameter-name set, old head loading before optimizer creation, and matched outer/seed training inputs and schedules.
5. Raw/reload and recipe/binary staging before held-label access, with cached-control and continuation metrics kept separate.

Reviewed source SHA-256 values: `scripts/extract_dinov2_views.py` `5710f7fb02cd0c301387be2d52faccccb91535452d6b4fd7a43c0b1736af2731`; `src/dino_stat_net.py` `6c6d2dbe9e33fe8d4a678b9dc91405c2afef91c955b249ff2bf53b7984019f5e`; `src/frozen_view_head_v2.py` `e2e6768f1509219c7960184d7cdfdecbbcbe4bf591936755e36916b815175625`; `src/frozen_view_head.py` `afa237d8965f468d39ede9f44d819f6d2f0a3ca3b04cf6aa2a3d9d3ce8b2b47a`; `src/data.py` `a4e0717bf02d4c6c5e8c2eb8762cbd12a4ed96bf11412c0af7605150601df93b`.
