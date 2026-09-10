# Completed strong-encoder coverage and one unfinished representation

Read-only inventory; no model launch/download. A cache with allocated shape is not a completed experiment.

| Source | Actual cache coverage | Recorded evidence |
|---|---|---|
| DINOv3-L384 | `data/dinov3_l384`: train8964×6×2048/test669×6×2048 float16, completion markers;8964unique train IDs verified. Screen3074 also complete. | Frozen selected head13.471348/13.631834; metric-head13.675171/13.402169; extra seeds13.258606/13.307858. CLS-only/patch-only both worse thanjoint. `experiments/dino/models/models_dinov3_finetune` contains config only, not completed fitted checkpoints. |
| DINOv2-giant336 | `data/dinov2_giant336_screen`:3074×6×3072 float16,3074uniqueIDs/complete marker. | `dinov2_giant_screen/results.json`:13.222183/13.220043. Frozen pooled giant is already tested; no live-job inference from old notes. |
| SigLIP2-SO400384 | `data/siglip2_so400m384`:8964train+669test×6×2304 float16, complete. | Main production family already fullrefit; aligned text priors and dense/local variants previously tested. Not a missing representation extraction. |
| Qwen3-VL4B | `data/qwen3vl4b_semantic_screen_r01`:3074×3×2560float16; known16exact;514.87sextraction,9.008GBallocated. Originalfold0 extension also complete. | Production defect joint transfer−.014453/−.010670 in `20260907_qwen3vl4b_defects_production_fold0_r01/results.json`; do not relaunch oldsemantichead as stronger unseen model. |
| Qwen2-VL2B siximages | `data/qwen2_vl_multiview_semantic_screen_r01`:3074×3×1536float16, complete. | Six-separate-image semantic representation already extracted/tested; not new. |
| TRELLIS | `data/trellis_latent_screen_r01`:3074×8×16³float16 plus3074×536float32, complete. | Pooled/raw spatial variants and expert preservation already tried; not an unextracted3D encoder. |
|3D-PAQA | r03screen3074, fold03003 and alltrain/test extensions already completed. | Frozen quality10% fold0 transfer+.047552/+.094478, but qualityAP−.010426/−.011469 (`20260907_paqa_quality_fold0_r01/results.json`). Positive calibration-dependent branch preserved and fullrefit done; not novel extraction. |

## Concrete unfinished signal: four late DINOv3 layers

`data/dinov3_multilayer_screen/train.npy` is allocated3074×6×8192float16, but only2062rows contain nonzero values and neither train_ids.csv nor completion marker exists. Do not train on it or trust/resume row identities. Failed smoke has0/2nonzero; corrected `dinov3_multilayer_smoke_v2` has2/2 and completion/IDs. `reports/fast_idea_validation.md:580` documents the earlier API fix and uncompleted launch. No completed multilayer head result found. Its manifest's train/cal/screen ID lists exactly equal current1553/500/1021, although metadata differs.

Cached checkpoint actually exists:
`/home/lockr/.cache/huggingface/hub/models--timm--vit_large_patch16_dinov3.lvd1689m/snapshots/30c1109559f65dea34316b0d4842d35c5771fe11/model.safetensors`,1,212,347,640bytes. The existing extractor `scripts/extract_dinov2_views.py:32` uses `forward_intermediates(indices=4, return_prefix_tokens=True,norm=True,output_fmt='NLC',intermediates_only=True)` because timm DINOv3 is Eva, not the older get_intermediate_layers API.

Representation layout is **four CLS chunks followed by four patch-mean chunks**, each1024wide. Correct matched8192control retains chunks3 and7 and zeros the other six; simply zeroing first6144 is incorrect. Existing `scripts/screen_feature_ideas.py --last-layer-only` implements that type of control. Earlier cross-path final-layer smoke maxabs.0043945 does not prove exact equivalence to the compact historical cache; newsamepath control must be produced from the same intermediate outputs.

Resource plan only: new versioned label-blind first16train runner, exact local checkpoint SHA/revision, same384organizerRGB6 and ImageNet normalization; original FP32weights/autocast versus fixed samepath8192zero-control, noPCA or feature fusion. Validate finite/nonzero16×6, exact retainedchunk/dtype parity, samebatchrepeat,8GiBcap, timing/RAM; only then estimate a NEW3074cache (~302MBfloat16), not the old incomplete one. Full8964 would be~881MB; no full extraction or matchedhead preregistered yet.

**Material policy blocker:** `reports/pretrained_licenses.md:14,29,35` says the user's permissive-license constraint excludes DINOv3 custom-license weights; `src/pretrained_policy.py` currently rejects this backbone. Historical caches predate that rule. No bypass is justified by cached availability. Root has been notified before any new resource preparation/execution; needs explicit scope reconciliation. This is therefore a technically concrete unfinished representation, not an unconditionally authorized next launch.

No evidence here supports a single model score19; oldfullrefit/nested results do not isolate representation gains. Multiple pooled heads, PCA and seed fusion were already explored and are not renamed as new findings.

Final decision: DINOv3 is excluded under the already recorded project policy; no new authorization question or resource launch is pending. The approved DINOv2-Lreg alternative received a bounded [actual layout audit](multilayer_layout_audit/REPORT.md): chunks3/7 match the final-layer cache exactly on all3074 objects, so no missing control correction was found. Existing multilayer gains remain mixed across seeds.
