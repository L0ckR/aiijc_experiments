# Pretrained feature extraction: license gate

Checked 2026-09-06. User requires an open license. Candidate policy: use
explicit permissive weight licenses (Apache-2.0/MIT/BSD) and separately check
implementation code. Unknown/custom/research-only terms are not approved.
Open weights do not imply that the pretraining dataset is publicly available.

| Exact candidate | Weights | Code | Decision |
|---|---|---|---|
| ConvNeXt-L, timm convnext_large.fb_in22k_ft_in1k_384 | Apache-2.0 | timm Apache-2.0 | Mean/max spatial feature screening at 384px |
| SAM ViT-B, timm samvit_base_patch16.sa1b | Apache-2.0 | timm Apache-2.0 | Spatial mean/max feature probe at 512 px; no segmentation decoder used |
| DINOv2 ViT-L/14 reg4, timm vit_large_patch14_reg4_dinov2.lvd142m | Apache-2.0 | timm Apache-2.0 | Next feature probe: CLS + patch means, optional multi-layer descriptors |
| SigLIP2, timm vit_so400m_patch16_siglip_384.v2_webli | Apache-2.0 | timm Apache-2.0 | Keep; already evaluated, semantic/dense features |
| DINOv3, timm vit_large_patch16_dinov3.lvd1689m | Custom DINOv3 License | upstream custom; timm implementation Apache-2.0 does not relicense weights | Excluded from permissive-license candidate track |

Sources:

- [Exact ConvNeXt-L checkpoint and Apache-2.0 model card](https://huggingface.co/timm/convnext_large.fb_in22k_ft_in1k_384).

- [SAM upstream explicitly licenses the model Apache-2.0](https://github.com/facebookresearch/segment-anything#license).
- [Exact SAM ViT-B timm checkpoint, Apache-2.0 model card](https://huggingface.co/timm/samvit_base_patch16.sa1b).

- [DINOv2 upstream code AND model weights license statement](https://github.com/facebookresearch/dinov2#license).
- [Exact DINOv2-L reg4 model card](https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m).
- [Exact current SigLIP2 image-tower model card](https://huggingface.co/timm/vit_so400m_patch16_siglip_384.v2_webli/blob/main/README.md).
- [timm implementation license](https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE).
- [DINOv3 terms](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).

DINOv3 terms include restrictions beyond permissive open-source licenses,
including reverse-engineering and specified end-use restrictions. Public
availability alone is insufficient for this project's new license gate.
This is a conservative candidate-selection decision, not a claim that the
competition use is necessarily prohibited by Meta's license.

DINOv3 experiments were started before this explicit user constraint. Current
fine-tuning and multilayer extraction are interrupted; prior checkpoints,
logs and caches are retained as historical research, not eligible final assets.
Incomplete caches remain incomplete and must not be consumed for training.

For distribution of an Apache-2.0 based solution, preserve applicable license,
copyright and NOTICE files and identify modifications. Review the exact pinned
checkpoint/revision and its notices again when preparing the final package.
No blanket license approval is given to other models in the same repository:
e.g. XRay-DINO and Cell-DINO have separate noncommercial terms.

Implementation: `src/pretrained_policy.py` contains an exact-name allowlist.
New extraction, frozen-head training and fine-tuning reject unreviewed weights
before proceeding. Historical generic classes are retained for reproducibility,
not an approval to resume excluded experiments.

DINOv2-L reg4 336 smoke completed on two real objects. Started screening
extraction for the fixed 3074 IDs (`data/dinov2_lreg336_screen`). This tests
features from a larger pretrained encoder, not a claim of improved F1 yet.

## Point-cloud candidates inspected, not approved yet

### OpenShape PointBERT no-LVIS: approved for bounded extraction

The exact [OpenShape/openshape-pointbert-no-lvis model page](https://huggingface.co/OpenShape/openshape-pointbert-no-lvis)
explicitly declares **MIT** for the checkpoint. The official
[OpenShape repository](https://github.com/kangtengjia/OpenShape) is Apache-2.0
and identifies this exact PointBERT no-LVIS checkpoint as trained on four
datasets excluding Objaverse-LVIS, with Z as gravity axis. Pin revision
`5725ec8eae321c84d8f6470faf37b3a3c40b7564`; local `model.pt` SHA-256 is
`b2063df60de050a039bba694920157ae6ce942991fe463ce76f5b89d95a2e0cb`.

The MIT inference-support package is used only to reproduce the released
encoder architecture. Inputs must be centred, unit-ball normalized 10,000-point
XYZ clouds with a fixed neutral RGB `[.4,.4,.4]` because meshes have no colour;
the published interface requires 6 channels and preserves Z-up orientation.
This approves a frozen-embedding probe only. It does not establish a quality
gain, nor approve other OpenShape checkpoints whose model-card licenses were
not separately reviewed.

- Uni3D: https://github.com/baaivision/Uni3D has MIT code, but
  https://huggingface.co/BAAI/Uni3D has no explicit weight model card/license
  in the inspected root listing. Upstream setup also requires PointNet2
  extensions and older timm/PyTorch versions. No weight download/installation
  initiated; do not infer a permissive weight grant merely from code license.
- OpenShape: https://github.com/Colin97/OpenShape_code is Apache-2.0 code;
  https://huggingface.co/OpenShape/openshape-pointbert-vitg14-rgb explicitly
  shows no model card. Checkpoint license remains unverified here.
- ULIP: https://github.com/salesforce/ULIP separately identifies BSD code and
  dataset terms; its linked https://huggingface.co/datasets/SFXX/ulip hosts
  resources. No checkpoint-specific permissive grant established in this audit.

These are documentation gaps in the checked sources, not claims of illegality
or proof that no permission exists elsewhere. None is on the allowlist.

## Tabular classifier candidate

TabICL v1.1 checkpoint `jingang/TabICL-clf/tabicl-classifier-v1.1-0506.ckpt`,
repository revision eaf789a, has BSD-3-Clause metadata in the exact model host:
https://huggingface.co/jingang/TabICL-clf and its file listing. Approved for
bounded local probe with tabicl0.1.4 (classifier code BSD-3-Clause), einops0.8.1.
Version2.2.0 was tried but rejected for checkpoint architecture incompatibility.
This approval does not automatically extend to the newer default v2 checkpoint
on the different `jingang/TabICL` repository; its license was not verified in
this attempt. Disable auto-download and supply the exact reviewed local file.
Use n_estimators=1 to avoid the library's default inference ensemble.

## Point-MAE checkpoint candidate, exact reviewed release

The authors' Mamba3D repository https://github.com/xhanxu/Mamba3D links directly
to https://huggingface.co/hanx/Mamba3D for released weights. That model card
explicitly declares MIT and lists pretrain_pointmae/ckpt-last.pth as the
ShapeNet Point-MAE pretraining checkpoint. Pin revision
8203ecea6891d4aa43c9f13c572102aa6b661625. Approved for checkpoint inspection
and bounded feature extraction; this does not approve all Mamba3D repository
code, whose top-level code license was not established here. The upstream
Point-MAE implementation has an explicit MIT LICENSE:
https://github.com/Pang-Yatian/Point-MAE/blob/main/LICENSE . Preserve its notice
if adapting code. Prefer safe weights-only checkpoint loading, no arbitrary
pickle execution or old CUDA extension installation. Download size capped600MB.
Do not claim encoder compatibility or useful features until loading and smoke
inference have been verified.

Sonata excluded: authoritative https://github.com/facebookresearch/sonata#license
states Apache-2.0 code but CC-BY-NC4.0 weights. Conflicting MIT metadata in
mirrors or older HF revisions does not override the original weight terms.

Architecture inspection correction: despite the pretrain_pointmae directory,
the checkpoint contains bidirectional Mamba mixers and local feature aggregation,
NOT a standard Point-MAE Transformer encoder. No full-encoder implementation
or compatibility claim is made. Only module.MAE_encoder.encoder.* is loaded
strictly into the local patch stem, whose operations match the MIT Point-MAE
Encoder class. Attribution preserved in licenses/point_mae.txt. No unlicensed
Mamba3D code or legacy extensions copied. This limited extractor intentionally
omits Mamba/global modeling and is identified as a local-stem descriptor.

## CLIP ViT-L/14 screening candidate (2026-09-06)

Exact weight card https://huggingface.co/timm/vit_large_patch14_clip_224.openai
declares Apache-2.0; HF API independently confirms apache-2.0 at revision
18d0535469bb561bf468d76c1d73aa35156c922b. Added exact identifier and revision
to pretrained_policy; extractor downloads from this pinned revision.
Initial cache uses CLS plus patch-mean internal visual features, NOT the
768-dimensional projected/normalized CLIP embedding required by LAION's
aesthetic head. Do not feed this cache directly into that head. A separate
projection compatibility check is necessary before aesthetic inference.

## LAION aesthetic V1 head

Reviewed https://github.com/LAION-AI/aesthetic-predictor/blob/main/LICENSE:
MIT, copyright2022 LAION AI. Exact head distributed in that repository,
no separate restrictive weight terms found. Pinned commit
6d122adad522ab246644d9dc1c6d7a3810ee255f; sa_0_4_vit_l_14_linear.pth
downloaded to data/pretrained/aesthetic. SHA256
2cd4e60f4f24ae3bcd57b847b13c1f3ba27edc28cc1a7f9ce74ee9f421243cba.
weights_only load succeeds: weight(1,768), bias(1). Not yet applied.
CLIP cache CLS1024 is after LayerNorm (verified timm architecture), but
requires the original visual.proj1024x768 plus unit normalization. Verify
numerical equivalence before producing aesthetics. Preserve MIT notice if
redistributing this head. This is not established as Sber's exact checkpoint.

## DINOv2 Giant verified source

Reviewed exact weight repository timm/vit_giant_patch14_dinov2.lvd142m:
https://huggingface.co/timm/vit_giant_patch14_dinov2.lvd142m/blob/main/README.md
Model card explicitly declares apache-2.0. HF API independently reports the
same license at revision dd22bb6485eeb29d67273f76d983061298bdc7f0.
Added only this exact backbone to allowlist. Download pinned to that revision,
model.safetensors/config.json/README.md only (no duplicate pickle checkpoint).
Giant is a new unmeasured candidate, not evidence of improved accuracy. Its
4.55GB checkpoint requires a memory smoke test before screen extraction.

## DGCNN full point-cloud encoder candidate

Weight card https://huggingface.co/torch-pointcloud/dgcnn.modelnet40-1024.an-tao
explicitly MIT, revision01bb7d275893028e658a13a229d09f93d2eab65c, derived from
antao97/dgcnn.pytorch. Original repository LICENSE is MIT(c)2020An Tao:
https://github.com/antao97/dgcnn.pytorch/blob/master/LICENSE
Original pretrained/model.cls.1024.t7 is distributed in the same repository,
with no separate restrictive weight terms found. Pinned original commit
07d534c2702905010ec9991619f552d8cacae45b. Use this native checkpoint for the
original architecture; converted HF checkpoint has a different parameter layout.
Native file downloaded to data/pretrained/dgcnn/model.cls.1024.t7, SHA256
d663bda244ab0c40bc5585e540e2b406051f29200438d4dad3b0a108acc6f651.
Safe weights-only load succeeds (70state entries). No network compatibility,
inference result or transfer-quality claim yet; adapted code must retain notices.


## Qwen2-VL semantic feature probe (2026-09-07)

Approved exact `Qwen/Qwen2-VL-2B-Instruct`, revision `895c3a49bc3fa70a340399125c650a463535e71c`: [official model card](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct/blob/895c3a49bc3fa70a340399125c650a463535e71c/README.md) declares Apache-2.0; downloaded LICENSE confirms Apache-2.0. Transformers4.51.3 implementation is Apache-2.0. Frozen local inference only; no remote inference service or label upload. [Exact local hashes](../experiments/image_backbones/reports/20260907_vlm_semantic_features_r01/weights_manifest.json).

The separately cached Qwen2.5-VL-3B checkpoint has custom qwen-research terms and was not used. This review does not extend to other Qwen weights.

The same approved Qwen2-VL-2B revision is used for local task-specific LoRA SFT in `20260907_vlm_sft_feasibility_r02`; no hosted inference or dataset upload is involved. This extends the experiment usage beyond the historical frozen extraction, without changing its weight license. The [VLM³ repository](https://github.com/facebookresearch/VLM3) declares FAIR CC-BY-NC and is not added to the project's permissive weight allowlist; the local experiment transfers the published SFT idea using our own adapter code and existing approved weights.
