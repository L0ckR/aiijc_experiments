# Проверка завершившихся кандидатов

- DINOv2 Giant336: извлечение завершилось, 3074 объекта; фиксированная
  selected-геометрия, seed42/43: 13.222183 / 13.220043.
  DINO-B336 контроль: 13.355561 / 13.190331. Нет устойчивого прироста.
- Shape distributions (120 признаков в неактивных слотах SigLIP-головы):
  13.620865 / 13.434548 против 13.625639 / 13.546130. Не продвигается.
- SigLIP unfreeze27: все три эпохи завершены. Лучший сохранённый checkpoint
  после третьей эпохи: same-rows-tuned 14.256829, cross-calibrated 13.884280
  против текущего лучшего 14.163815. Delta -0.279535,
  paired bootstrap95 [-0.528024, -0.014692]. Не заменяет лучший рецепт.
  Источник: siglip_fullblocks_final_comparison.json. Валидация development,
  не независимая: на ней уже выбирались checkpoints и идеи.
- Colab: непосредственная проверка worker_live=true для PID6144 и PID4488.
  SigLIP fine1 step700/8964; DINO fine1 step6800/8964; один общий Tesla T4.
  Оба обучения на всей выборке продолжаются, финальных сабмитов пока нет.
- Новый запуск CLIP ViT-L224: PID326613, reports/clip_l224_extract.log;
  фиксированная подвыборка, seed42, pinned Apache-2.0 weights. Пока без метрики.

Цель отдельной модели >16 не достигнута. Предыдущий исследовательский ход
дал новую подтверждённую гипотезу Sber CLIP+SVM; этот ход проверил завершённые
эксперименты и запустил извлечение нового бэкбона.

## CLIP follow-up

Raw normal-map cache completed3074, peak GPU1288404992 bytes.
CLIP-L224 selected head seeds42/43: 13.340505 / 13.502059,
below SigLIP control13.625639 /13.546130. No promotion.
RBF SVM PCA128 + geometry completed, C1 score12.317285;
all settings in clip_l224_svm/results.json. This is an adapted internal-feature
probe, not exact reproduction of Sber's unspecified CLIP representation.
Neutral-shading extraction launched separately, PID327564/session35067,
reports/clip_l224_shaded_extract.log; same3074 IDs, pinned weights, no labels.
LAION aesthetic head license checked and checkpoint downloaded; inference
not yet implemented because projected768D CLIP compatibility must be verified.

## Aesthetic projection and first ablation

Implemented scripts/extract_clip_aesthetics.py: original visual.proj projects
cached normalized CLS1024 to768, unit-normalized before linear LAION head.
Verified against full pretrained timm visual forward on a seeded input:
max absolute error5.7220459e-6. Exact cache revision and head SHA256 checked.
Generated data/clip_aesthetic_screen:3074x10 (six scores + mean/min/max/std).
Unit tests cover scale invariance, statistics, zero-norm rejection; auxiliary
cache test verifies10D ID alignment and train-only standardization. Four tests pass.
SigLIP + aesthetic inactive-slot seeds42/43:13.580544/13.676857 versus
13.625639/13.546130; mixed, mean gain0.042816, not enough to promote.
Extra seeds44/45 launched in reports/siglip_aesthetic_extra.
Colab live check: SigLIP PID6144 fine1step1200/8964, DINO PID4488
fine1step8300/8964. Neither full-data training has finished yet.

## Shaded CLIP replication

Shaded CLIP head seeds42/43/44/45:
13.718538 /13.768255 /13.695380 /13.664795.
Same-backbone raw comparison on42/43 gives mean+0.322114,
paired-row bootstrap95[-0.034544,0.640861]; not conclusive by itself.
Shaded RBF-SVM PCA128: C0.1=12.502011, C1=12.768028. Still below heads.
Shaded aesthetics added to SigLIP:13.680101 /13.735840 /13.615402 /13.706061.
Compared with original controls,42/43 mean+0.122086,
conditional bootstrap95[-0.017371,0.266444];44 decreases while45 increases.
No final-model promotion. Raw aesthetics extra44/45:13.589527 /13.746270,
also mixed compared with raw SigLIP controls.

Started expanded shaded CLIP extraction PID329215/session90331:
data/clip_l224_shaded_expanded, reports/clip_l224_shaded_expanded_extract.log.
Manifest reports/siglip_asinh_expanded/manifest.json:2996train/500cal/2465screen.
Once complete, evaluate head using this exact split manifest (not compact
default), and derive aesthetic features for an expanded SigLIP ablation.
Existing full-refit recipes remain unchanged; >16 remains unverified/unachieved.

## Single joint encoder head

One trainable head on shaded CLIP + raw SigLIP descriptors (no prediction
averaging):13.981990/13.402273, seeds42/43. Same-width zero-CLIP control:
13.730903/13.638044. Mixed contribution, mean+0.007658; do not promote.
Added --zero-primary with required --secondary-cache so the control preserves
input width and random initialization. Test checks preserved view/half layout.
All107 unittest tests pass (reports/tests_latest.log).
Started train-only channel-standardized versions and matched zero control:
reports/clip_siglip_joint_normalized and _control. This tests whether different
encoder scales are causing unstable fusion; no score available at launch.
Expanded shaded extraction verified PID329215 live,1608/5961 observed.

## Normalized fusion replication and full point encoder

Normalized joint CLIP+SigLIP seeds42/43/44/45:
13.839345/13.954284/13.769286/13.938316; matched normalized zero-primary:
13.494898/13.378551/13.423037/13.394957. All four positive.42/43 conditional
paired-row CI[0.172509,0.780450], mean+0.460090. Controls themselves are
weaker than original SigLIP, so this is not a claim of+0.46 over best baseline.
Next priority: expanded joint head on shaded cache currently4008/5961.

Implemented full native DGCNN encoder (four dynamic EdgeConv stages, max+mean
2048D, k20,1024 area-sampled centered/unit-radius points), MIT attribution in
licenses/dgcnn.txt. All70 native checkpoint entries load strictly, SHA256
guarded. Two-object CPU smoke0.44s finite; two unit tests pass (graph convention,
point permutation invariance). Full extraction and random-init matched control
running: data/dgcnn_screen and data/dgcnn_random_screen, logs dgcnn_extract.log
and dgcnn_random_extract.log, sessions83599/29874. No transfer metric yet.
Use train-only PCA64 plus inactive geometry slots after caches complete.

Colab observation incident: next exec on mesh-full-siglip returned
"appears to be lost (404/401). Cleaning up." Subsequent status reports local
session not found. This is NOT proof of remote worker termination; CLI removed
its local handle. `colab sessions` is still pending (session79352). No VM reset,
new runtime or duplicate training has been started. Last authoritative live
worker observation remains the earlier PID6144/PID4488 check.
All110 unit tests pass after DGCNN and2048D cache tests.

## Expanded CLIP results and Colab authentication

Expanded joint normalized head13.759991/13.823993; standalone shaded CLIP
13.735615/13.820141. Joint mean+0.014114, CI[-0.257559,0.285079]: no useful
gain for the extra encoder in this comparison. No promotion to full-fold yet.
Expanded SigLIP+aesthetic13.686562/13.992780 versus original
13.568228/13.973162. Small positive pair, further44/45 candidate and unchanged
controls launched (siglip_aesthetic_expanded_extra / _control_extra).

Colab sessions command finally terminated by requesting Google OAuth anew,
then aborting because no authorization code was entered. Remote assignment
list was NOT obtained. This identifies an authentication blocker, not proof
of lost VM or stopped jobs. Asked user asynchronously to run `colab sessions`
in WSL and complete browser authorization, entering the code only in terminal.
No cloud training restarted. Local DGCNN extraction still progressing.

## Full-fold shaded CLIP preparation

Expanded aesthetic extra44/45:13.823197/13.719314 versus13.761443/13.820190.
Across42..45 mean gain~0.024708, mixed; not adopted in final model.
Started full CLIP shaded feature cache data/clip_l224_shaded_full, session9038,
reports/clip_l224_shaded_full_extract.log (808/8964 train observed).
This is frozen feature extraction, not full-data supervised training. It enables
fold0 evaluation with training IDs only from folds1+2, preserving validation.
Next: train_frozen_views.py --cache data/clip_l224_shaded_full --loss bce
--output models_clip_shaded_bce, then gradient smoke and last4-block fine-tuning.
No head/full-fold fine-tune has started yet.

Enabled matching shaded preprocessing in finetune_dinov2.py and exact pinned
CLIP weights in DinoStatNet. Test requires bit-exact preprocessing equivalence
to frozen extraction with shading on/off. Fine-tuning rejects revision mismatch.
All111 tests pass. This does not prove end-to-end CLIP fine-tuning yet; gradient
smoke remains required once a fold head exists. Remote full-refits unchanged.
DGCNN pretrained/random still active,1700/3074 observed.

## CLIP gradient and descriptor compatibility smoke

Real pinned CLIP-L224 model, six synthetic views,12 synthetic geometry values,
seed42, last4 blocks unfrozen: matched DinoStatNet outputs against frozen
extractor descriptors + same head (atol/rtol1e-5). Backward passed: every
trainable backbone parameter has finite gradients, some nonzero, first frozen
block has none. Trainable backbone parameters50386944; peak1648086016 bytes.
Synthetic loss0.037522 is only a smoke check, NOT any task accuracy evidence.
This verifies architecture/gradient readiness; dataset/head-specific smoke
still required once trained fold head exists. Added unit test for pinned CLIP
revision passed to timm. Current jobs remain active; no remote retry without auth.

## Local patch maximum probe

Checked prior ASL experiments: colab_asl_results13.558456/13.712411 already
lost to matched13.782449/13.760507. Do not repeat this rejected loss setting.
New bounded hypothesis: local patch maximum may preserve small defect responses
suppressed by mean pooling. Added --patch-pooling max to existing extractor;
test verifies CLS preserved and all prefix/register tokens excluded. Mean/std
defaults unchanged; fine-tuner continues rejecting non-mean caches.
Started DINO-B336 max cache on fixed3074 IDs, data/dino_b336_patchmax_screen,
reports/dino_b336_patchmax_extract.log, session50625. Compare with original
DINO-B336 selected head13.355561/13.190331 after complete. No score yet.
CLIP full cache5608/8964 and DGCNN pair2500/3074 observed live.

## Completed caches and dispatched training

DGCNN pretrained/random caches complete3074x2048 in632.07/631.58s. Dispatched
SigLIP selected heads with train-only PCA64 in inactive slots:
reports/siglip_dgcnn_screen and siglip_dgcnn_random_screen (42/43).
DINO patch-max cache complete3074; head dispatched reports/dino_patchmax_screen.
CLIP shaded train cache complete8964 (test extraction still running at dispatch).
Started train_frozen_views fold0 BCE40epochs on CPU, models_clip_shaded_bce,
reports/clip_shaded_full_head.log, session28028. Only folds1+2 train the head;
fold0 is validation, not full-data supervised training. Train cache is immutable
and complete before use; no need to wait for unrelated test feature extraction.
All113 tests pass. No new trained metrics at dispatch.

## DGCNN replication and real CLIP fine-tuning

DGCNN selected+PCA64 seeds42/43:13.666056/13.712963; random-control
13.598463/13.372780. Extra44/45 pretrained13.533451/13.649660 versus random
13.689100/13.678924. No consistent pretraining benefit across four seeds.
Original SigLIP control also remains competitive; no promotion.
DINO patch-max12.695682/13.077470, below mean pooling13.355561/13.190331:
reject, do not re-extract or fine-tune this variant.

CLIP shaded full cache complete8964train+669test. Head40epochs finished,
best checkpoint cross-calibrated13.869380 vs best SigLIP14.163815,
delta-0.294434 (clip_shaded_head_comparison.json). Real dataset fine-tune
smoke passed three2-step epochs; finite gradients and actual backbone updates,
peak2236675584 bytes. Smoke weights are NOT used as training initialization.
Started fresh from immutable best frozen head, last4blocks,3epochs, fold0:
models_clip_shaded_finetune, reports/clip_shaded_finetune.log, session22899.
Training only folds1+2, no full-data supervised local training or submissions.
Goal>16 not achieved; Colab still awaits user OAuth restoration.

## Head regularization control

Frozen CLIP head validation peaks early while training loss continues falling.
Did not repeat dropout0.6, already rejected in earlier DINO screening. Added
finite nonnegative --weight-decay option (default0.01 unchanged), tested on
expanded shaded CLIP with same8epochs and42/43. WD0.1:13.720487/13.704266;
WD1.0:13.724155/13.757262; original WD0.01:13.735615/13.820141. Both settings
lose on both seeds. Reject for this recipe; no fine-tune setting changes.
All113 tests pass. Actual CLIP fine-tune PID335529 confirmed active, first
epoch1500/5961 at latest logged observation. No validation result yet.

## Deeper CLIP and self-intersection proxy

12-block CLIP smoke completed with trainable152210897 parameters and
peak4112037376 bytes, finite nonzero gradients and updates in all three smoke
epochs. Full 12-block comparison started from the same immutable frozen head
as 4-block run, same fold0/seed/loss/three epochs: models_clip_shaded12_finetune
(PID342335). It is an individual model, not a blend. Latest observed epoch1
5200/5961; validation pending. Four-block fine-tune best14.022237 same-fold,
cross-calibrated13.923676, below current SigLIP14.163815.

New label-free topology spike: DGCNN transfer did not persist across seeds and
existing topology lacks strict non-adjacent triangle crossings. Added bounded
AABB broad phase + segment/triangle test, sampling at most2048 faces and
20000 candidate pairs; excludes shared-vertex adjacency and intentionally
does not claim exhaustive/coplanar detection. Tests first failed for missing
API then passed: crossing detected, disjoint/adjacent excluded, ten finite
features exposed. Smoke10 meshes:10x10 finite in5.37s. Full fixed-screen CPU
extraction started data/intersection_screen / reports/intersection_extract.log
(PID343924); 116 tests pass. It may be rejected after matched 42/43 head test.

Point-BERT research: HF card torch-pointcloud/point-bert-base.dvae.xumin-yu,
revision ef1dfc2e5de122dea5a85c950ec863f93e5b940e, declares MIT and says
self-supervised ShapeNet-55 pretraining (27.6M). torch-pointcloud0.0.1 installed
only for synthetic API feasibility; no checkpoint downloaded or prediction
claimed. Direct upstream URL in card could not be independently resolved, so
do not add it to allowed backbones until source provenance is stronger.

## Completed independent 3D routes

The full 12-block CLIP run finished. Best retained epoch remains epoch1,
cross-calibrated14.159691 versus SigLIP2 fine-tune14.163815 (delta-0.004124;
bootstrap95%[-0.270729,0.228301]); it is not promoted. Epoch2/3 same-fold
scores14.150078/14.112319 confirm later overfit.

OpenShape PointBERT no-LVIS was independently license-checked: exact MIT
checkpoint revision5725ec8eae321c84d8f6470faf37b3a3c40b7564, SHA256
b2063df60de050a039bba694920157ae6ce942991fe463ce76f5b89d95a2e0cb. Full
fixed3074 cache used 10,000 deterministic area-uniform XYZ points, centroid
centering, unit max-radius, Z-up and neutral RGB(.4,.4,.4), yielding3074x1280
embeddings in555s. Two-seed SigLIP fusion13.572649/12.949255 loses to exact
same-width zero-spatial controls13.626928/13.769776. Reject frozen OpenShape
for this task; no full refit/submission is justified.

Strict crossing proxy full cache completed3074x10. Candidate13.575143/13.729837
also loses to identical zero control13.590485/13.862260; reject this auxiliary
feature rather than infer that all mesh topology is useless.

Supervised DGCNN route: added an eleven-label fresh head on the reviewed native
MIT DGCNN encoder, loaded all compatible pretrained layers, and trained one
full fold-0 epoch over5961 train meshes with512 deterministic area-surface
points. It produced qualityF1.330887, artefactF1.423898, score7.547847. This
is far below the gate, so a multi-epoch1024-point run is not a rational route
to16 and was not started. Full test suite after additions:120 passed.

## High-resolution detail crops: controlled rejection

Crop audit on1536 real 512px views found four overlapping75% crops retain
foreground more reliably than non-overlap2x2 (all crops >=1% foreground98.57%
versus89.84%). Full fixed3074 cache was therefore built with original frozen
SigLIP full-view descriptor plus the maximum of four 384px crop descriptors
per view:3074x6x4608, label-free,909s. Candidate fixed-screen scores were
13.873833/13.812940 (seeds42/43), apparently above historical compact base.

An exact same-width control copied the full descriptor and appended zeros;
it scored13.944830/13.806281. Crop deltas are-0.070998/+0.006658, so the
apparent gain came from a wider head rather than detail features. Reject crop
max pooling and do not start a costly crop fine-tune. Full global descriptors
remain appropriate for scale; no claim is made that every high-resolution or
multi-instance architecture is exhausted.
