# TripoSG surface response: one bounded new-information proposal

Reviewed 2026-09-10. **Initial proposal: a resource and numerical-contract pilot of the frozen TripoSG VAE encoder plus decoder. Direct upstream execution is now deferred: subsequent transitive-source review found a required non-permissive dependency.** This is an unmeasured research hypothesis. No weights were downloaded, no environment was changed, and no model or training was run during this review. The root owns registration, execution decisions, and the central registry.

The proposed information is how a pretrained continuous surface representation disagrees with a raw mesh at specified coordinates. This differs from another loss/head grid on the same six images and geometry summaries. It has a plausible route to information about local irregularity, but no evidence yet of a challenge-score gain or a route to >19. An autoencoder can reconstruct defects faithfully; reconstruction response is not an anomaly label.

## Exact checkpoint and license

Use only the VAE in **VAST-AI/TripoSG**, not the image encoder, background remover, or 1.5B flow generator. The official weight card and repository-level license state MIT. **Correction from subsequent dependency inspection:** the required transformer module carries the Tencent Hunyuan Community License and explicitly subjects its code to those terms; the VAE imports `DiTBlock` from that module. The earlier blanket claim that all required code was MIT was incomplete. The complete VAE has a separate file, so downloading the entire generation repository is unnecessary. [Official weight license](https://huggingface.co/VAST-AI/TripoSG/blob/2c1c516d22d58db486a058d98d31bb6177344e06/README.md), [code license](https://raw.githubusercontent.com/VAST-AI-Research/TripoSG/fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c/LICENSE).

| Field | Verified value |
|---|---|
| Code revision | `fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c` |
| HF revision | `2c1c516d22d58db486a058d98d31bb6177344e06` |
| Checkpoint | `vae/diffusion_pytorch_model.safetensors` |
| Size | 970,685,468 bytes |
| Published SHA256 | `a2e667c24927a5a35e5f19fcb4c75890e9399aa966b6db8131d7df733a750c8b` |
| Full VAE | 356 tensors, 242,662,017 parameters, all stored F32 |
| Encoder + quant | 125 tensors, 28,453,504 parameters |
| Decoder + post_quant | 231 tensors, 214,208,513 parameters |
| Public access | HF API returned `private=false`, `gated=false` on review date |

Size/hash/access were rechecked through the official API; counts were recomputed from the existing saved safetensors header. [Pinned checkpoint](https://huggingface.co/VAST-AI/TripoSG/blob/2c1c516d22d58db486a058d98d31bb6177344e06/vae/diffusion_pytorch_model.safetensors). Local evidence: [header audit](/home/lockr/projects/ai_challenge_main_stage/reports/single19_triposg_candidate/metadata/header_audit.json), [full saved header](/home/lockr/projects/ai_challenge_main_stage/reports/single19_triposg_candidate/metadata/safetensors_header.json).

**A download is still needed.** The prior manifest explicitly says `checkpoint_downloaded=false`. Searches of project data, standard Linux/Windows Hugging Face cache paths, and the known Windows artifact/runtime directories found no TripoSG checkpoint. This is a bounded search, not a scan of every mounted disk. The prior package is source and input preparation, not loaded weights. [Prior manifest](/home/lockr/projects/ai_challenge_main_stage/reports/single19_triposg_cpu_feasibility/manifest.json).

## What the pretrained target actually means

TripoSG learns a truncated signed-distance representation with surface-normal and eikonal supervision. Its training preprocessing makes meshes watertight, removes interior structures and some small invisible components, then samples the resulting surfaces. It is therefore a prior over processed surfaces; open or thin valid designs can disagree with it. The paper describes high-quality data filtering, but this does not establish that VAE reconstruction error predicts our labels. [Paper, sections 3.3 and 4.4](https://arxiv.org/html/2502.06608v1).

**The published raw-mesh normalization and exact TSDF clipping/value scale are not established by the inspected sources.** The official inference example accepts already prepared `surface_points` and `surface_normals`, randomly chooses 204,800 rows, and extracts a zero isosurface within approximately [-1.005,1.005]. It does not implement a raw mesh transform. [Official VAE example](https://raw.githubusercontent.com/VAST-AI-Research/TripoSG/fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c/scripts/inference_vae.py).

Retain the explicitly experimental adapter from the previous CPU gate: `x' = (x - AABB_center) / (longest_AABB_side/2)`, producing a longest side of 2. Uniform positive scaling leaves unit face-normal directions unchanged. Save the original center/extent and transform. Do not describe this as exact upstream preprocessing. Do not convert decoder magnitudes to physical distance or interpret directional slopes as an eikonal residual with expected value 1. The initial proposal uses empirical response-value distributions only.

## Input and sparse-query contract

The VAE consumes `[1,204800,6]` XYZ plus normals and produces a deterministic posterior mean `[1,2048,64]`. The default query selection is 8192 point candidates followed by native FPS to 2048; fixed item seeds and evaluation mode are necessary. The decoder supports arbitrary query coordinates and reuses a cache across chunks, so full-grid decoding and marching cubes are unnecessary. Its public wrapper accepts `num_chunks`, which is actually the number of query points per chunk. [Pinned VAE implementation](https://raw.githubusercontent.com/VAST-AI-Research/TripoSG/fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c/triposg/models/autoencoders/autoencoder_kl_triposg.py).

The proposed, not yet implemented adapter is:

1. Draw encoder points by area over **all original finite nondegenerate faces**. Preserve original face winding; obtain each normal from the selected triangle cross product. No welding, filling, smoothing, remeshing, orientation repair, component removal, or label-conditioned preprocessing. Zero-area faces have zero sampling measure; record their count and all other rejected/invalid input conditions explicitly.
2. Draw 2048 additional original-surface query points with an independent item-keyed RNG namespace. They must not be reused encoder rows or FPS query centers. Preserve selected original face IDs and barycentric coordinates. Draws can land on the same triangle; independence is about the sampling stream, not forbidding shared faces.
3. For each query `(x,n)`, decode at `x`, `x+0.005*n`, `x-0.005*n`, all in normalized coordinates. Offset size is fixed before labels and is 0.25% of the raw longest side. Normals are original-face normals, not normals predicted by the VAE or estimated from its reconstructed surface. Never clip offset coordinates back onto the raw mesh.
4. With responses `s0,s_plus,s_minus`, form four channels: `abs(s0)`, `abs(s_plus-s_minus)`, `abs(s_plus+s_minus-2*s0)`, and `min(abs(s_plus),abs(s_minus))-abs(s0)`. Summarize each with mean, median, p90, p99: **16 candidate features**. These are proposed features, not source-author definitions. They are symmetric to swapping the two offsets; raw signed outputs remain saved for numerical diagnosis.
5. Retain posterior-mean latent mean/max/std pooling, 192 values, as the direct encoder comparator. Retain per-query responses and query provenance for resource inspection, even if a later full cache only needs summaries.

The four response channels deliberately avoid assuming an outward sign convention or a physical TSDF value scale. They do not solve raw-domain mismatch. Uniform area sampling can miss tiny defects, and none of these inputs transmits triangle connectivity directly.

## What was already tried, and what changes here

| Actual past scope | Evidence and distinction |
|---|---|
| TripoSG encoder + quant preparation | [Candidate](/home/lockr/projects/ai_challenge_main_stage/reports/single19_triposg_candidate/README.md) and [CPU gate](/home/lockr/projects/ai_challenge_main_stage/reports/single19_triposg_cpu_feasibility/manifest.json): deterministic inputs for 32 small meshes, selected with a 10,000-face ceiling; no pretrained forward. Proposed classifier used pooled encoder latents. This proposal adds the 231 decoder/post_quant tensors and surface queries; it does not relabel the old preparation as failed training. |
| TRELLIS raw occupancy latents | [Completed extraction](/home/lockr/projects/ai_challenge_main_stage/experiments/geometry/reports/20260907_trellis_latent_screen_r01/experiment.json): 64³ raw triangle occupancy, latent8×16³, followed by pooled and spatial-CNN heads. Those negative recipes did not query a continuous surface decoder at independent raw coordinates. |
| Normal diffusion response | [Completed screen](/home/lockr/projects/ai_challenge_main_stage/experiments/geometry/reports/20260907_normal_diffusion_response_screen_r02/README.md): deterministic 2D normal smoothing response; +0.032195/−0.018881 and lower quality AP. This proposal is a learned 3D surface prior, not another smoothing schedule. |
| PointNeXt local information | [Native local head](/home/lockr/projects/ai_challenge_main_stage/experiments/dino/reports/20260910_pointnext_local_head_r01/REPORT.md) and [frozen transfer](/home/lockr/projects/ai_challenge_main_stage/experiments/dino/reports/20260910_pointnext_frozen_extended5890_r01/REPORT.md): local stage tokens initially helped, then local−zero −0.050610/−0.264758 on the extension. This limits confidence in another compact-screen-only feature gain; it does not test the proposed decoder response. |

PAQA's quality scores and global features were also extracted and evaluated; this proposal is not another pretrained quality-score checkpoint. Qwen3 conditioning, shaded CLIP, and extra camera directions likewise do not supply the selected continuous surface response.

The search also found a genuinely recent specialized release, **CMDS-AD** (2026). Its official checkpoint path is category-specific industrial RGB/normal inspection, and inference needs original RGB, real/estimated normals, DINO, and Marigold. Our textureless arbitrary meshes do not provide that matching input or category contract. This makes it a poorer direct next pilot despite its date; it is not evidence against all specialized anomaly models. [Official CMDS-AD pipeline](https://github.com/Junhaocai27/CMDS-AD).

## Resource feasibility and the next 16-case gate

Analytical lower bounds from the saved header: full VAE weights occupy **0.904 GiB FP32 or 0.452 GiB FP16**. One encoder `[1,204800,512]` FP16 tensor is 0.195 GiB; materializing its eight-head 2048×204800 attention scores costs **6.25 GiB FP16**, so efficient SDPA must be required. Batch1 frozen inference is plausible on the RTX4070TiSUPER16GB, but the full VAE peak has never been measured here. Use an initial 8 GiB process allocation budget with at least 9 GiB available, no backward, and decoder chunks of 1024 query positions. This is a gate to measure, not a claim of a measured peak. The 6144 sparse query positions need one decoder latent pass with cache reuse.

The old native-FPS blocker has changed: a separate [PointNeXt runtime](/home/lockr/projects/ai_challenge_main_stage/experiments/dino/reports/20260910_pointnext_native_runtime_r01/REPORT.md) now has verified Python3.10/Torch2.1-cu118/torch_cluster1.6.3 native operators. That does not establish compatible diffusers or TripoSG attention behavior. Reuse a compatible isolated environment only after source/import checks; do not silently modify the main or PAQA environments. Instantiate the actual `TripoSGVAEModel` explicitly because checkpoint config names a different class. The upstream FPS import is commented. Full strict load must cover all 356 keys, not only the 125-key encoder subset.

The resource pilot should use 16 training objects selected without target labels, spanning deterministic raw-face-count strata and including the largest eligible input. The old small-mesh sampler's 110 MiB RSS is not a large-mesh bound. Process area weights in bounded chunks without truncating faces; keep raw inputs immutable. Require input/query hashes, finite arrays, valid unit normals, full-weight SHA, strict state load, repeatability across fresh processes, and sparse-decoder chunk equivalence. On a subset, compare FP16 responses to FP32 using the same fixed points and FPS indices before treating 0.005-scale offsets as numerically resolved. Geometry-only fixtures should cover a closed solid, a thin open surface, and a reversed-winding copy; they establish response behavior, not challenge label truth.

Record actual extraction time, allocator peak and CPU RSS. Stop rather than reducing point or token counts automatically on failure. No matched classifier is justified if responses are nonfinite, dominated by precision error, or require unbounded mesh preprocessing. Review-time free disk: Windows C: approximately187 GiB, WSL root approximately6.7 GiB; stream per-mesh inputs and put any eventual checkpoint/cache on the external artifact volume. A full3074×204800×6 FP32 input cache would consume about14.07 GiB and is unnecessary.

## Minimal matched information pilot after the resource gate

The initially suggested historical train1553/cal500/development1021 manifest does **not** have a verified matching current-KD control. That classifier proposal is not ready to execute. Use the current outer-dev/cal/held partitions with their exact KD controls, or register and audit a newly trained teacher/student within a separate compact partition before comparison. Never reuse a current outer model if its training IDs overlap the compact evaluation rows. No classifier split is selected here.

Keep the accepted base model frozen and replay it exactly. Train one small zero-initialized residual branch with the same capacity and fixed optimizer budget in two arms: **A = 192 pooled VAE latent values + 16 zero slots; B = identical192 values + the16 response features**. Standardize using training rows only; preserve identical base logits, warm states, permutations, head size, epochs and calibration policy. Primary contrast B−A asks whether decoding adds information beyond the same encoder. B must also beat the unchanged accepted base, not merely recover a weakened auxiliary comparator. A third trained capacity sweep is unnecessary.

The primary decision must include aggregate score, quality AP, per-label AP and paired uncertainty across both seeds. An inexpensive development gate can require both score deltas positive and mean improvement at least0.15 before committing a full feature extension; this cutoff is a proposed budget decision, not a significance test. Freeze every recipe, probability file and calibration before evaluating any extension. Given PointNeXt's failed transfer, a compact gain alone is insufficient for promotion. Exact feature and prediction replay on newly extracted objects precedes extension scoring.

This augmented system uses two pretrained encoders at inference and must not be called the final single-backbone solution. If the source transfers, it can motivate a separately controlled distillation experiment or a standalone geometry VAE classifier. No such gain, successful compression, completed resource check, or new submission is claimed here.

## Correction after adversarial and transitive-source review

The VAE's imported transformer is not covered by an established permissive-only dependency chain. [Pinned required source](https://raw.githubusercontent.com/VAST-AI-Research/TripoSG/fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c/triposg/models/transformers/triposg_transformer.py) contains an explicit Hunyuan Community License header and usage restrictions. Root verified the saved source and the official pinned URL. This changes the execution decision: no direct upstream runtime, download, or GPU pilot is started under the project's permissive-only constraint. A separately reviewed compatible implementation from permissive components would be a new port with its own numerical/provenance requirements, not removal of a license notice.

Other pre-execution issues remain measurable requirements for any later eligible implementation. Decoder query coordinates are explicitly converted to latent dtype, so FP32 construction alone cannot protect offset precision under a half-precision model. Compare the four derived response channels, including cancellation-sensitive second differences, against FP32 at identical points and saved FPS indices. Encoder evaluation mode alone does not seed NumPy's local default_rng: pass an explicit item seed, use deterministic native FPS start, record candidate/FPS indices, and select posterior mean.

The resource-only16-case question remains separate from classification. The older compact split cannot inherit an allegedly accepted currentKD control without proving training/evaluation disjointness. No score gain, feasible full forward, or successful permissive implementation is established.
