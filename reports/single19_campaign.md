# Individual-model campaign, 2026-09-06

Requested target: >19/20 on local validation, w1=w2=10. Continue independent
experiments in parallel locally and in Google Colab. No completed model reaches
the target. The active best is one SigLIP2 SO400M384 encoder plus a trainable
image/geometry head: cross-calibrated development fold0 **14.288069684**.
Its probabilities are `models_siglip2_metric_finetune_v1/oof_image_fold_0.csv`.

## Completed CPU experiments

| Experiment | Result | Decision |
|---|---|---|
| Supervised PLS2 + ridge | 12.982978 vs PCA control12.968844 | Reject; paired95% delta[-.520128,.554438] |
| Metric BCE + quality ranking0.1 | 13.106850/13.445787 vs13.325875/13.619748 | Reject; both seeds worse |
| Exact joint distribution over1024 defect combinations | Expanded seeds42–45:13.833646/13.838811/13.774680/13.915948 | Weak/mixed; mean+.073729 vs standard control, sensitive to calibration |
| ConvNeXt-Large, completed2epochs | Full-fold0 cross-cal13.968869 vs metric SigLIP14.288070 | Not promoted; paired95% delta[-.663548,.011131] |

These screen values use their own fixed train/calibration/evaluation IDs and
must not be ranked directly against full-fold0 fine-tune. The reports preserve
the split manifests, controls, probabilities, and validation limitations:
`single19_cpu_pls_v1/summary.md`, `single19_metric_rank_results.md`, and
`single19_head_joint_audit.md`.

## Running GPU work

- Existing local ConvNeXt-Large completed and released the GPU. Output
  `models_research/convnext_large_fold0`. Its8964 fold assignments exactly match
  the reference. Final OOF/TTA cross-calibration13.968869; see
  `single19_convnext_large_comparison.json`. It is not a new best score.
- New local SigLIP2 metric confirmation: output
  `models_research/single19_siglip_metric_fold1`, log
  `reports/single19_siglip_metric_fold1.log`, exec session12296. Starts from
  `models_siglip2_bce_fold1_v1/fold_1.pt`, trains only other folds,3epochs,
  last4blocks, metric loss, grad-scale1024, accumulation8. No validation result
  at launch. This is a second-fold development confirmation, not an untouched
  test because historical model selection has used these data.
- Matched local BCE fine-tune control: output
  `models_research/single19_siglip_bce_fold1`, log
  `reports/single19_siglip_bce_fold1.log`, exec session48898. Same source head,
  fold, seed,3epochs, architecture, and optimizer as metric confirmation;
  only the loss weighting differs. Started after ConvNeXt completed.
- Google Colab session `single19-aug` allocated successfully after the server
  reported no active sessions. CUDA Tesla T4 with15360MiB verified. Dispatched
  isolated `/content/single19_aug` workerPID1448: SigLIP2 metric fold0 with train-only
  foreground normal reflection. Reuse the immutable fold0 frozen head and
  compare with the existing no-augmentation metric baseline. No full-refit
  model or all-label normalization may initialize this validation experiment.
  Download/evaluation/training status must be verified before reporting a score.
  Bundle61.1MB was uploaded with chunk/file hashes. Runtime observation confirms
  stage `downloading_pngs` and live worker;8964 training PNGs requested, no test
  PNGs. Collect outputs with `scripts/single19_colab_collect.py` after completion.
  Subsequent verified observation: all8964PNG hashes pass, all3×2-step gradient
  smoke epochs show actual backbone updates, and fresh fold0 training is running.
  Remote SigLIP HF snapshot5269a45a3c4b03a8efae511eac9bcacdf4bf55e9 matches local
  weights. It is observed provenance; the historical source config did not
  enforce a SigLIP revision. Cloud first-epoch score is still pending.
- Dense spatial gate: `data/single19_dense_screen`, extract process400914,
  exec pipeline9333. New learned decoder sees foreground-weighted8×8 spatial
  bins per view plus unchanged global features and geometry. Frozen pinned
  SigLIP extraction followed automatically by CPU candidate/zero-spatial
  matched controls,8epochs,seeds42/43. Measured extraction GPU peak0.835GiB;
  labels excluded from features, fold0 excluded from screen, five tests and
  independent numerical/protocol review pass. Score pending.

## New opt-in augmentation

`src/normal_reflection.py` flips raw uint8 maps horizontally and inverts their
red normal component only where any RGB channel is below245. White background
is preserved. The historical reflection in `src/data.py` inverts the background
too. Existing recipes/replay retain that implementation; the new fine-tune
option `--normal-flip` provides an isolated experiment. Evaluation preprocessing
continues to match the frozen cache exactly. This is a hypothesis about useful
augmentation, not proof of the renderer's normal-coordinate convention or a
measured score improvement. Shaded maps are rejected by the new option.

Independent real-data audit:96 training objects/576views;76.1754% background.
New reflection changes no background pixels and preserves threshold occupancy
on this sample. Historical reflection alters every background pixel. The
existing SigLIP fine-tune baseline used **no reflection**, so the new cloud job
tests adding augmentation, not a repair of that baseline. Camera-space normals
are suggested by observed positiveZ but the renderer convention is unverified.
See `single19_normal_flip_audit.md` for limits on arbitrary RGB inputs.

Verification:129 unit tests passed, including background preservation,
foreground channel inversion, invalid-input rejection, and unchanged default
fine-tune preprocessing. `reports/single19_tests.log` contains the run.
After dense/cache-download additions,136 discovery tests pass in
`reports/single19_tests_latest.log`; three separate Drive-restore tests also pass.

## User-requested Drive cache

Uploaded and independently verified the3.53GB immutable cache in
`gdrive:ai_challenge_main_stage/cache_v1`:20matchingfiles,zero MD5/size differences.
Two restoration helper files were added. The original cloud runtime terminated
before cloud OOF collection; no cloud score is available. Replacement T4
`single19-reuse` successfully mounted Drive read-only and copied all19archives
with SHA256 verification. Runtime restoration and all8964PNGhashes passed.
Fresh cloud metric+normal-reflection fold0 pipeline dispatchedPID7118,
foreground supervision session24895. No measured cloud score yet.
See `single19_drive_cache.md` for exact layout and current connection status.

## Latest independent checks

Dense spatial batch32 gains did not survive matched batch64 confirmation:
seed42 +.029723,seed43 −.015808,mean+.006958. No expanded dense run is approved.
DINO train-only masked-domain adaptation completed the matched original224/
adapted224 gate. Seed42:13.309287→11.650489;seed43:12.858797→11.575606.
Mean−1.470995 with both quality AP and defect F1 decreasing. Reject this recipe;
no further GPU allocation or supervised third arm.

Fold1 epoch1 immutable snapshots: metric14.232869 vs BCE14.020223,
paired difference+.212645,95%CI[−.006982,+.395110]. Frozen head14.182089.
Both fine-tuning jobs continue; these are intermediate snapshots, not final
cross-fold conclusions. Best completed individual fold0 score remains14.288070.

## Interpretation

Metric weights were already correct. Current qualityF1=.725159 and defect
weightedF1=.703648 cannot reach19 through threshold tuning alone. Local-to-LB
gap~.65 is directly supported for CatBoost; other recorded recipes have
different gaps and validation protocols. User target remains unchanged.
See `single19_metric_audit.md` for exact CSV identities and calibration caveats.

Latest verification:146discovery tests passed; four additional isolated Colab
SDK timeout-wrapper tests passed without network access or package mutation.

Replacement cloud runtime also terminated server-side, confirmed by fresh
`colab sessions` at17:36–17:38MSK. Pipeline had dispatched but no cloud OOF was
retrieved. Investigate session lifecycle before another allocation; Drive cache
remains uploaded and verified. Local metric/BCEfold1 jobs remain live.
Next authorized gate: train existing SigLIP attention pool along with last4blocks,
fixed fold1epoch1 comparison; implementation/2step memory-gradient smoke pending.

## Continued single-model work after cache restoration

The data/representation audit found no new alignment/preprocessing defect:
32-row CPU checkpoint replay max probability error2.88e−8, exact6viewimage
layout and408geometrycolumn ordering. Strong frozen-head train/validation
histories indicate overfitting, not an undertrained head.
See `single19_representation_ceiling_audit.md`.

Metricfold1 epoch2 same-row score14.459558 is below its epoch1 score14.536752;
epoch3 is running and the best OOF remains epoch1. BCEfold1 epoch2 training
finished and is evaluating. Do not substitute same-row scores for cross-calibration.

Attention-pool gate implementation passed CPU invariance/gradient/budget tests.
Actual no-checkpointing GPU2step smoke updated all13pooltensors and kept all279
frozen tensors bitwise unchanged. Peak allocation3,002,984,960bytes;
reserved3,240,099,840bytes. Full-run comparison is fixedepoch1 vs metricfold1
savedepoch1, retaining schedulerhorizon3 and baseline no-checkpointing mode.
Latest full discovery suite:153tests pass (`single19_tests_pool_latest.log`).

Colab lifecycle audit found keepalive termination occurred after endpoint404,
with no observed explicit shutdown or explanatory quota error. Platform cause
remains unknown (`single19_colab_lifecycle_audit.md`). A new Contents-only
monitor bounds network waits; `single19_colab_supervise.py` streams actual
training logs back to local disk and rejects duplicate dispatch. These improve
future observability; they do not prove a fix for runtime deletion. Three
supervisor tests pass. No third allocation was made during this audit.

Attention-pool full gate dispatched successfully:PID416205, session57319,
`models_research/single19_siglip_pool_fold1`, log
`reports/single19_siglip_pool_fold1.log`. No gradientcheckpointing;4.5GiB cap.
Exactly1epoch executed with schedulerhorizon3. On successful training exit,
`compare_single_models.py` automatically writes paired cross-calibrated results
against immutable metricfold1epoch1 to
`reports/single19_siglip_pool_fold1_comparison.json`.

## Parallel CPU hypotheses from error audit

Quality plus simple/lowpoly/noisy account for approximately71% of measured
score deficit;112/143fixed-recipe qualityfalsepositives contain one of those
three defects. Geometry-only corrects99qualityerrors but creates241additional
ones; important geometry inputs already exist in the singleSigLIPmodel.
See `single19_signal_priorities.md` and `single19_visual_error_review.json`.
Two extreme image reviews suggest that smoothness/triangle counts alone are
insufficient; this does not prove incorrect labels or an accuracy ceiling.

Authorized two separate fixed CPU gates: (1) train-only2xrelative quality-negative
weight for the three-label union, normalized to keep total negative budget;
(2) visual-conditioned scaling of geometry embeddings versus a matched zero-
condition control, a single jointly trained classifier. Both8epochs,batch64,
seeds42/43,CPU2threads each, noGPU and no evaluation-label weights.

Exact-input audit completed: all8964trainPNGbytes, decodedRGBpixel tensors and
cachedSigLIPdescriptor values are unique. No exact conflicting-input groups
were found; their oracle imposes no ceiling below20. This does not exclude
semantic ambiguity or near-duplicates (`single19_cpu_duplicate_audit/results.json`).

Targeted quality-negative2x gate completed:seed42 control13.325875→12.913828;
seed43 control13.619748→13.673999. Mean difference−.178899, mixedseed outcome.
QualityAP changed+.002155/+.001284 but score gain did not confirm. Do not
promote this weighting recipe or select its one favorable seed.

Visual→geometry CPUgate compact results:seed42+.017022,seed43+.264559,
mean+.140791,pairedrow95%CI[−.028164,+.316295]. QualityAPmixed; this is
provisional evidence, not promotion. Expanded4seedCPUconfirmation is running
(session12880) with unchangedrecipe and independently reviewed single-model
implementation.

Exact split counts from saved manifests correct earlier nominal shorthand:
compact learning1553/calibration500/screen1021; expanded learning2996/
calibration500/screen2465. Calibration IDs are identical between these screens;
all learning rows originalfold2, all calibration/screen originalfold1.
Use saved IDs as authoritative, never nominal requested1536/512counts.

BCEfold1 epoch2 bestOOF was captured immutably in
`reports/single19_bce_fold1_epoch2` after same-row score14.412201552;
cross-calibration is pending. Epoch3 continues. This selectedepoch2 versus
othermodelsepoch1 is exploratory, not the controlledpoolgate comparison.

BCEfold1epoch2 independent cross-calibration:14.221908962,
qualityF1=.736956522,weighteddefectF1=.685234374. Difference vsBCEepoch1
+.201685649,95%CI[−.041386,+.456555];vs metricepoch1−.010959770,
95%CI[−.214542,+.196711]. The earlier metricepoch1 advantage does not
establish a stable final loss-function advantage; matched3epoch jobs continue.
Artifacts and hash checks in `single19_bce_fold1_epoch2/README.md`.

Visual→geometry expanded confirmation completed (8CPUfits,127seconds):4seed
deltas+.142738/−.057595/+.186520/−.166596;mean+.026267,
paired95%CI[−.054790,+.101427]. QualityAPmean+.002589 and defectweightedAP
mean+.000901, but scoregain tiny/mixed. NoGPU/full-refit promotion.
`single19_visual_geo_gate_expanded/README.md` records the complete comparison.

User explicitly requested switching Colab credentials to another supplied code.
Both supplied codes were attempted once and rejected by Google with invalid_grant;
no new-account GPU allocation could yet be tested. Existing credential cache was
not replaced on failure. A fresh OAuth flow is waiting for the user's new code
in live localTTYsession41126; its PKCE verifier stays in that process. Do not
restart the flow after the user sends its code. No authorization code or token
is written into these project artifacts.

User supplied a fresh OAuth code for the waiting flow; exchange succeeded and
Colab credential cache was atomically replaced with mode0600. T4
`single19-alt` allocated successfully, current authwait is resolved. Existing
Drive access was independently refreshed locally; persistent Drive credentials
remain local. rclone/FUSE3 tools verified in the new runtime.
First mount attempt reached its25second startup deadline with no logged access
error; its process was stopped and temporary credential deletion confirmed.
Retry uses60second mount budget and boundedSDKexecution. Dependencies and exact
SigLIP weights are prefetching concurrently, remotePID3038. Cloud training has
not been dispatched in this newest VM yet.

Bounded local throughput probe paused BCEPID397845 for90seconds and automatically
resumed it (plus independent100second recoverywatchdog). Otherlocaljobs continued.
No demonstrated throughput gain from that coarse probe; no prolongedpause or
checkpoint restart applied. All three localGPUjobs remain live.
Latest broad suite160tests passed, plus a new attach command-routing unit test.

2026-09-06 18:39 MSK update: single19-alt was authoritatively absent from
server sessions at 18:24; no training or predictions were recovered. Runtime
termination cause remains unknown. A fourth T4, single19-ui, was allocated
using the successfully exchanged credential. Native notebook URL did not give
the user the expected session; browser attachment is unconfirmed and is not
used as evidence. Fast bootstrap staging is in progress through CLI, skipping
Drive mount preparation. The verified Drive cache remains durable and available.
Metric fold1 finished epoch3 training and is evaluating; BCE epoch3 and pool
epoch1 continue. No completed model above 19 has been obtained.

18:43 MSK: fourth T4 kernel confirmed alive. Contents upload of the second
overlay hit120s timeout; read-only kernel listing proved no dispatch and only
core overlay present. Remaining small overlays were transferred through kernel
execution, readback hashes checked, FAST_PIPELINE_READY received. Foreground
fast dispatcher is now running (local exec82049), dependencies installed, exact
HF weights and PNGs downloading concurrently. GPU preflight still pending.
Latest unittest discovery:169 tests passed; pytest is not installed, so the
repository unittest suite was used. No score update yet.

18:45 MSK: fourth T4 early gradient preflight PASSED all3epochs×2trainrows.
Last tracked backbone update2.503395e-6; peak3291920896bytes. No validation
score from this smoke. Runner is waiting for all8964PNG hashes before full
training;1000downloaded in latest log. This confirms actual GPU execution
under current OAuth, not native UI attachment or runtime persistence.

18:50 MSK: prior goal turn made concrete progress: fourthT4 actualGPU
preflight passed. Currentserver session query still lists sameT4; streamPNG
counts advance (>4400). All3localGPU PIDs confirmedlive. Contentsread recovered
HTTP200 in0.474s; currentcredentials valid, no proof of priorstale token.
Independent NPZconnectivity review found coincident-position indexfragmentation
on realtrainmeshes, forbidding claims of preserved originalOBJconnectivity.
Rawindexed topology feasibility remains bounded to128train meshes. Prototype
price exceeds30min forcompact3074 atideal4workers; CSRoptimization andexact
equivalence checks authorized before anycompact extraction. No fullcache/GPU
promotion and no automaticvertexwelding.

18:53 MSK: raw-index topology baseline completed128 selectedfold2meshes;
119pass,9explicitoversized-face-budgetrejects,369.90s total,750.16MiB peakRSS.
Estimatedfullcache7.65CPUhours/1.86GiB is a projection over acceptedrows,
not proof of coverage. CSR equivalence+oversized tests pending; compactcache
notstarted. DirectContents OOF collector implemented with4unit tests; initial
result/history404 is expected before firstvalidation, no lostVM inference.

18:58 MSK: full Colab training started, fold0 metric+normalflip,5961train/3003val.
Direct images_complete.json confirms all8964SHA256; saved in
single19_colab_ui_images_complete.json. Remote job log confirms first100steps
(32seconds), backup single19_colab_ui_remote_job.log. CLIstream stoppedupdating
afterPNG7300 while Contentsread continued advancing; no restart was performed.
Small-file collector accepted a real existing producer result and rejected a
modified inconsistent history (single19_colab_oof_collector_real_check.json).
CSR topology feasibility now128/128 including all9oversized baselinecases;
peak1527.96MiB under2GiB bound, estimatedcompact4workers16.17min. CPUagent
launches only exactcompact3074 cache withcoverage/timeout barriers; modelagent
prepares matched3arm2seed jointhead gate, no newGPU job.

19:04 MSK: compact extraction safely aborted after276committedrows when
a4.99M-face mesh exceeded2GiB address-space budget. No READY written, valid
rows preserved. Independent largest7.716M-face singleton passed4GiB/120s gate
in26.58s wall,3612MiB peakRSS. Resume uses existingverifiedrows, regular
4workers at2GiB and a serial4GiB oversizedlane; no row removal.
Three-arm topologyhead passed independent13tests and fullbatch64CPUgradient
smoke. Training conditional on completecache+independentaudit; predictions
will retain cal/screen IDs. CloudContentslog verified800trainingsteps, despite
intermittenttransport errors and staleCLIstream. Local3training PIDs live.

19:12 MSK: metricfold1 full3epoch training finished successfully. Epoch3
same-row14.469243806 is below epoch1 best14.536751810. Final selectedepoch1
OOF bitwiseidentical toimmutableearly snapshot, crosscal14.232868732,delta0.
Finalauditedsnapshot reports/single19_metric_fold1_final.
FreedGPU slot now runs boundedlast1block fold1 gate: samehead/metric/seed,
oneepoch with3epoch scheduler versus oldlast4blockepoch1. Three2step smoke
epochs passed withrealupdates, peak2.071GiB. Fullgate exec2213, automatic
comparison aftersuccessfultraining. Strongeroverfitcontrol hypothesis, no
claim of scoregain; provenance in single19_siglip_last1_fold1_provenance.json.
Broad suite186passed before latest2isolatedwaiter tests (alsoPASS).
