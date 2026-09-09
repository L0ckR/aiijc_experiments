# Data-grounded follow-ups: input and training audit

Read-only proposal. No training, score recomputation, label editing, additional mesh-wide scan or model download. “Not tested” below means no completed matching recipe was found in the current ANALYSIS/EXPERIMENTS and named prior reports; it is not an exhaustive proof about every historical script.

## Actual production input and missing information

The seven-source full-refit recipe is pinned in `experiments/ensembles/reports/20260909_stack7_full_refit_r01/gpu_recipes.json`. Its FIVE image producers consume the ORGANIZER color normal-map PNGs through `scripts/refit_seven_gpu_producer.py:170` and the strict six-view dataset. SigLIP384 uses .5/.5 normalization; DINO336 uses ImageNet normalization and cache-matched bicubic resize. ConvNeXt224/320 uses the original six-view transform. There is no NormalShading or foreground crop in the actual SigLIP/DINO cache configs. The two remaining sources are tabular, not image backbones.

The NEW localization experiment instead consumes regenerated flat normals transformed into GRAYSCALE by `NormalShading`, with a known sphere-fit rig. Exact3074 parity is with the old twelve-native cache's first6views, NOT with organizer PNGs. Do not use its score to say color normals, twelve cameras or the production image path were directly replaced in a matched experiment.

Three predetermined first-train meshes were inspected only for schema:

| ID | vertices | faces | fields |
|---|---:|---:|---|
|000ad3b9-75cf-4b8f-9786-de63f9a8ffa8|7414×3 float32|14800×3 int32|vertices,faces|
|00799efb-779a-4180-ae4f-bc40adcb5603|199950×3 float32|400000×3 int32|vertices,faces|
|009e4a71-e189-4c9b-be9f-b9b166bb83c6|1278×3 float32|2512×3 int32|vertices,faces|

These three files offer no UVs, texture images, original materials, object category or reference clean mesh. This is a bounded sample, not a claim that every NPZ was rescanned. Normal colors are not texture; “remove texture” is therefore not a justified production intervention.

Lowpoly can depend on triangulation/shape approximation that a shaded visible surface hides. Noisy may be localized or topological despite a clean silhouette. Simple/quality require intended object complexity and utility: inspected good objects include planar text/cut-outs, while elaborate objects can carry simple. Larger view count cannot establish intended quality. Geometry supplies connectivity, but counts alone do not locate defects or distinguish intended disconnected parts from corruption. The near-copy pair has almost identical pixels and coordinate sets but ambiguous triangle equivalence; it is evidence to investigate input ambiguity, not authority to rewrite labels.

## What has ALREADY been tested

- Six versus twelve native cameras: `20260907_dino_twelve_view_screen_r01`, direction inconsistent across seeds. Current stack7 uses six.
- Global plus8×8 spatial tokens and last4 adaptation: `20260908_siglip_spatial_adaptation_screen_r01`, one seed improves, one falls. Generic “patch pooling” is not new.
- Four75%-crops and512vs384: recorded in ANALYSIS, tiny matched gain+.009062; generic more pixels is not a new strong hypothesis.
- Flat/smooth lowpoly rendering: expanded96+96 separation weakened (AUC.661296/AP.576163); not a demonstrated solution.
- SigLIP last4 versus all27 LoRA: warm13.669082,last4 13.547402,all27 13.325482. DINO-Lreg last4/all24 LoRA both below warm. Scope/rank/one-epoch recipe matter: these do not constitute dense DINO-B all12 training, but they strongly caution against advertising more adaptation as an automatic gain.
- PAQA, VLM frozen/SFT, scalar boundary/topology, and now spatial localized-edge projection have actual archived outcomes. None should be relaunched as a “new architecture” merely by renaming inputs.

## TWO not-yet-measured contrasts worth prioritizing

### 1. Component-level semantics and relative arrangement (new input organization)

**Status:** explicitly proposed previously (`ANALYSIS.md`, component-crop embeddings+relative spacing), but no completed matched component-relational experiment found. It differs from whole-frame75%crops/maxpool and pooled scalar component counts.

**Evidence:** good text/cut-out objects and set/simple errors show that disconnectedness and low complexity are not sufficient label definitions. Existing full connectivity can identify parts, but current image heads only see pooled whole-object views and scalar summaries. Relation between recognizable parts and their size/spacing is largely lost.

**Fixed contrast:** build an exact-weld component decomposition without sampling faces. Both arms receive the SAME full-object six-view descriptors, SAME scalar geometry/count/size/spacing descriptors, SAME component images/descriptors and a fixed maximum-area component policy with explicit overflow aggregate. Control uses symmetric component mean/max; candidate adds a small relational head using normalized pairwise centroid distance and component scale. This isolates learned relationships rather than adding descriptors only to the candidate. Component crops use native rendering and retain their original relative scale separately; never overwrite organizer images or scale features. Start with predefined set/simple specialist outputs; hold other binaries and quality fixed. Train only fixed1553, cal500 thresholds, screen1021 explicitly reused development, seeds42/43. A later outer comparison needs producer-excluded rows; no test adaptation.

**Resource gate:**16 label-blind objects, at most8 foreground-bearing component render groups plus overflow. Reuse pinned DINO-B encoder. Budget render/cache ≤30minCPU4 and extraction ≤20minGPU, tiny head ≤2minCPU; these are proposed hard budgets, not measured throughput. Abort/report low component visibility or excessive fragmentation instead of silently discarding tiny parts. Establish a meaningful mapping for text strokes/mesh seams first. No pretrained 3D package is required.

**Risk:** segmentation may reflect exporter vertex duplication or text glyphs rather than semantic parts; whole-object context may already contain the useful information. Neither a score gain nor clean component annotations are available yet.

### 2. Dense DINO-B adaptation depth plus a real generalization learning curve (training test, NOT a new raw signal)

**Status:** production already trains partial encoders end-to-end; do NOT call this the first fine-tune. A controlled dense all12 DINO-B336 versus dense last4, preserving the actual warmed head and budget, was not found among completed LoRA-depth experiments. Those tested other parameterizations/backbone sizes and are negative prior evidence.

**Fixed contrast:** common external pretrained DINO-B; same train-only40epoch warmed head, identical geometry/normalization/train order. Dense last4 control versus dense all12, fixed3image epochs and LR/scheduler/seed42; optional seed43 only under a preregistered replication rule. Gradient checkpointing/microbatch2+accum4 preserves effective8 and declared tail handling. Save every epoch for DESCRIPTIVE train/cal curves, but use fixed epoch3 as the primary checkpoint; no held checkpoint selection. Cal-only thresholds and fixed outer held remain separate. Add a frozen-head control only if its initialization and additional head optimization are genuinely matched.

**Resource gate:** first16train-only forward/backward with checkpointing, no scores; reject if device memory exceeds available8GiB budget or projection exceeds45min for1553 per arm. No actual dense-all12 memory/throughput claim has been measured here. Last4 full8964 actually cost14.10min, providing an anchor, not proof all12 will fit or help. If the user instead wants a sample-size learning curve, use predetermined nested-dev25/50/100% subsets with one fixed external cal/held; it is a separate experiment, not validation on all8964 used for fitting.

**Risk:** training losses are already small and earlier LoRA adaptation hurt. More capacity can worsen generalization. The point is to distinguish optimization/representation limits from overfit, not to promise a large increase.

## What actual8964 training histories do and do not show

Primary sources: each `fits/full_<source>/fit_report.json` under the full-refit report. All use8964 training objects and fixed final checkpoints. There is no independent validation set left inside that full-refit stage.

| Producer | Actual image training | Train loss epoch1→final | End-to-end scope | Full seconds |
|---|---|---:|---|---:|
|SigLIP|40head warm +3image epochs|.033920→.012255|dense last4 blocks+norm+head; earlier blocks frozen|2775.08|
|DINO-B|40head warm +3image epochs|.152234→.033458|dense last4 blocks+norm+head; earlier blocks frozen|846.08|
|ConvNeXt-tiny|8epochs|.398755→.031398|full visual backbone+head|1154.83|
|ConvNeXt-small|8epochs|.383107→.026533|full visual backbone+head|2083.58|
|ConvNeXt-base|8epochs|.374293→.020275|full visual backbone+head|4000.53|

Sig warm train loss falls.383475→.006232; DINO.391046→.007193 over40epochs. Sig image optimizer executed3363updates/0skips; DINO3359/4skips. Conv small/base retain the explicitly chosen validated legacy final-tail loss divisor. These train losses confirm substantial task fitting and leave no basis for describing production as merely a frozen-feature study. However, falling train loss is NOT a generalization learning curve, cannot establish that longer training helps, and cannot identify the ideal epoch. Base runtime includes a slow final epoch; do not infer relative architecture cost solely from that wall time.

Recommendation: prioritize the component-relational information test if a new input contrast is needed. Treat dense-depth learning curves as a bounded uncertainty-reduction study, with the negative all-depth LoRA history prominent. Neither proposal implies a target score such as19 is attainable from current inputs/labels.
